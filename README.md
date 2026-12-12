# ASTE

Official PyTorch implementation of **Adaptive Spectral Topology Encoding with Temporal Dynamics for EEG Emotion Recognition**.

ASTE combines spectral-topology maps and temporal EEG signals for emotion recognition. The examples below prepare DEAP, SEED and SEED-IV data and run the within-subject, leave-one-subject-out (LOSO) and cross-dataset protocols.

## Installation

Run the commands from the repository root with Python 3.11.

```bash
git clone https://github.com/Gothicsyf/ASTE.git
cd ASTE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints-tested.txt
```

## Prepare EEG data

Obtain the official EEG time-series distributions from [DEAP](https://www.eecs.qmul.ac.uk/mmv/datasets/deap/) and [SEED](https://bcmi.sjtu.edu.cn/home/seed/). Point the commands to the directories containing the Python-format DEAP subject files (`s01.dat`, etc.) and the SEED 200-Hz subject/date MAT files and `label.mat`.

```bash
python preprocess.py --dataset deap --input /path/to/data_preprocessed_python --output inputs/deap.pt
python preprocess.py --dataset seed --input /path/to/Preprocessed_EEG --output inputs/seed.pt
python preprocess.py --dataset seed-transfer --input /path/to/Preprocessed_EEG --output inputs/seed_transfer.pt
```

The DEAP reader takes the first 32 EEG channels, applies a third-order zero-phase Butterworth notch around 50 Hz, discards the 3-s baseline and uses the 60-s stimulus period. The released filter uses 49–51 Hz edges, configurable with `--notch-hz`. The manuscript specifies the centre and filter order. Valence and arousal use the cutoff `rating > 5`. Preprocessing also writes `inputs/deap.ratings.csv` for BSAT evaluation.

For each trial, the encoder divides EEG into non-overlapping 1-s windows, estimates power with five concentration-weighted DPSS tapers (NW = 3), and computes log band power with a trial-specific offset equal to the second percentile of positive band powers. It smooths within the trial over five windows and projects electrode values onto a 32 × 32 grid using Clough–Tocher interpolation. Training and validation loaders share normalization statistics fitted on the training partition.

| Input | Spectral electrodes | Bands (Hz) | Time samples per channel |
| --- | ---: | --- | ---: |
| SEED within-subject / LOSO and SEED-IV | 62 | 1–4, 4–8, 8–14, 14–31, 31–50 | 200 |
| DEAP | 32 | 4–8, 8–14, 14–20, 20–31, 31–45 | 128 |
| SEED for transfer | 32 matched by name to DEAP | Same as DEAP | 200, resampled to 128 by the transfer loader |

For [SEED-IV](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html), use the 200-Hz time series with session subdirectories `1/`, `2/`, and `3/`. Copy the three lists of 24 trial labels from the provider’s ReadMe.txt into a JSON array in session order (one array of integer class IDs 0–3 per session).

```bash
python preprocess.py --dataset seed-iv --input /path/to/eeg_raw_data --seed-iv-labels /path/to/session_labels.json --output inputs/seed_iv.pt
```

## Within-subject and LOSO training

```bash
python train.py --config configs/deap_within_valence.yaml
python train.py --config configs/deap_within_arousal.yaml
python train.py --config configs/seed_within.yaml
python train.py --config configs/seed_iv_within.yaml
python train.py --config configs/seed_loso.yaml
```

Within-subject runs group windows by complete trial, independently for each DEAP participant or SEED/SEED-IV participant–session. An outer five-fold stratified group split selects the test trials (seed 3407). The first split of an inner five-fold stratified group split selects validation trials from the outer training partition (seed 3407 + 1000 + zero-based outer-fold index). LOSO runs 15 folds per SEED session. For test participant *i*, the next participant in cyclic order provides validation data and the other 13 provide training data. The SEED reader preserves the supplied loader’s subject numbering and records the mapping back to the original filename and date in the tensor metadata.

## Cross-dataset training

For source-only training and frozen-model BSAT evaluation, run:

```bash
python train.py --config configs/deap_to_seed.yaml
python train.py --config configs/seed_to_deap.yaml
```

For the main transductive UDA experiments, run:

```bash
# DEAP to SEED
python train_uda.py --config configs/uda/deap_to_seed.json

# SEED to DEAP: source initialization, baseline adaptation, full ASTE
python train_uda.py --config configs/uda/seed_stage0.json
python train_uda.py --config configs/uda/seed_stage1.json
python train_uda.py --config configs/uda/seed_to_deap.json
```

Each UDA configuration specifies the source training and validation subjects, initialization, pseudo-label thresholds, prototype alignment, compactness loss and output directory. The full stages use AdamW at 0.00025, batch size 512 and 50 epochs. For DEAP → SEED, the example starts from random weights. To use the baseline initialization recorded for the reported run, append `--init-checkpoint /path/to/baseline_repro/checkpoints/best.pt`. For SEED → DEAP the three commands regenerate the initialization chain in order.

## Evaluation

The UDA runner selects a checkpoint using source-validation accuracy and uses validation loss to break ties. It then evaluates on the target set and writes metrics and predictions under `results/`. Use the same evaluation reader for UDA, BSAT, LOSO and within-subject outputs:

```bash
python evaluate.py --run-dir outputs/uda/deap_to_seed
python evaluate.py --run-dir outputs/seed_loso
```

## Acknowledgements

This repository was organized and refined with assistance from OpenAI's ChatGPT. All code and documentation were reviewed by the authors, who retain full responsibility for the content.

## Citation

Record the Git commit used for your run alongside the configuration snapshot. See [implementation provenance](docs/reproducibility.md) for the relationship to the reported experiments. Citation metadata are available in [CITATION.cff](CITATION.cff). The manuscript cites the earlier [Zenodo archive](https://doi.org/10.5281/zenodo.22282693).

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE).
