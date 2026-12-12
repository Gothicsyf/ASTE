"""Train main transductive ASTE from a direction-specific JSON configuration."""
import argparse
import json
from pathlib import Path

from utils.transfer.support import build_cross_dataset_bundle, make_logger, save_json, seed_everything
from utils.uda import forward, reverse, support


def run(config):
    out = Path(config["output"])
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {out}")
    if set(config["source_train_subjects"]) & set(config["source_val_subjects"]):
        raise ValueError("Overlapping source train and validation subjects")
    seed_everything(config["seed"])
    device = support.resolve_device(config["device"])
    model = support.build_experiment_model(config["init_checkpoint"], device, config)
    reverse_direction = config.get("direction", "forward") == "reverse"
    if reverse_direction:
        bundle = support.build_reverse_cross_dataset_bundle(config)
        train = reverse.train_balanced_uda
        kwargs = {"batch_builder_source": support.reverse_source_batch_builder}
    else:
        bundle = build_cross_dataset_bundle(config)
        train = forward.train_balanced_uda
        kwargs = {}
    log = make_logger(out / "run.log")
    save_json(out / "config_snapshot.json", config)
    save_json(out / "dataset_stats.json", bundle.stats)
    result = train(model, bundle, device, config, out, log, use_teacher=False,
                   use_prototypes=config["use_prototypes"], **kwargs)
    save_json(out / "stage_summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--init-checkpoint", help="Override the initialization in the configuration")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.init_checkpoint:
        config["init_checkpoint"] = args.init_checkpoint
    run(config)
