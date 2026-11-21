# ASTE

Official PyTorch implementation of **Adaptive Spectral Topology Encoding with Temporal Dynamics for EEG Emotion Recognition**.

ASTE combines spectral-topology representations with a temporal EEG branch. This repository covers the DEAP and SEED within-subject protocols, SEED LOSO, and bidirectional source-only and frozen-model BSAT evaluation. SEED-IV, the main transductive UDA pipeline, private-data experiments and ablations are outside the scope of this release.

## Installation

```bash
git clone <repository-url>
cd ASTE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data preparation

Download DEAP and SEED from their official providers and follow their respective licenses. This repository does not redistribute either dataset.

The training code expects preprocessed PyTorch files containing aligned frequency and time-domain samples. Raw EEG preprocessing and RDE-SI construction code are intentionally not included. The main fields are:

```text
freq_imgs, time_windows, freq_labels,
freq_subjects, freq_sessions, freq_trials, freq_trial_keys,
time_subjects, time_sessions, time_trial_keys
```

DEAP frequency images are expected as `[N, 5, 32, 32]` and time windows as `[N, 32, 128]`. SEED frequency images are expected as `[N, 5, 32, 32]` and time windows as `[N, 62, 200]`.

For SEED within-subject and LOSO runs, use maps constructed from the 62-electrode montage with bands 1–4, 4–8, 8–14, 14–31 and 31–50 Hz. DEAP within-subject and both cross-dataset directions use bands 4–8, 8–14, 14–20, 20–31 and 31–45 Hz. For cross-dataset runs, build both sets of maps from the same 32 name-matched electrodes listed in manuscript §4.1.1. In particular, use a separate SEED input file for transfer. Its spectral maps must already use the matched montage and common bands, while its time-domain tensor retains the full SEED channel order for the transfer loader to select and reorder.

Edit the paths at the top of the selected file under `configs/`. No local dataset path is committed to Git.

## Training

All model, optimizer, protocol, runtime and output parameters are read from YAML files.

Both within-subject protocols use nested **trial-level** splits keyed by `freq_trial_keys`. A trial remains entirely in exactly one of train, validation or test.

```bash
# DEAP within-subject valence
python train.py --config configs/deap_within_valence.yaml

# DEAP within-subject arousal
python train.py --config configs/deap_within_arousal.yaml

# SEED within-subject
python train.py --config configs/seed_within.yaml
```

SEED LOSO runs 15 cyclic folds independently in each of the three sessions, with 13 training, one validation and one test participant per fold. Use `protocol.sessions` to select specific sessions.

```bash
python train.py --config configs/seed_loso.yaml
```

Cross-dataset source-only and frozen-model BSAT experiments use the same entry point. The manuscript's separate pseudo-label/prototype-based main UDA pipeline is not included in this minimal release:

```bash
python train.py --config configs/deap_to_seed.yaml
python train.py --config configs/seed_to_deap.yaml
```

Use `--print-command` to validate a configuration and inspect the resolved runner arguments without starting training:

```bash
python train.py --config configs/seed_within.yaml --print-command
```

## Evaluation

The strict runners evaluate the test split only after the validation-selected checkpoint is frozen. To display the saved evaluation artifact:

```bash
python evaluate.py --run-dir outputs/seed_loso
```

## Repository structure

```text
ASTE/
├── configs/          # Reproducible experiment configurations
├── models/           # ASTE model variants used by the main protocols
├── utils/            # Data interfaces, training engines and metrics
├── train.py          # Unified training entry point
└── evaluate.py       # Evaluation artifact reader
```

## Acknowledgements

This repository was organized and refined with assistance from OpenAI's ChatGPT. All code and documentation were reviewed by the authors, who retain full responsibility for the content.

## Citation

Please use the metadata in [`CITATION.cff`](CITATION.cff). The archived release is available on [Zenodo](https://doi.org/10.5281/zenodo.22282693).

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).
