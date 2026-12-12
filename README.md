# ASTE

Official PyTorch implementation of **Adaptive Spectral–Temporal Encoding with Dynamic Frequency Modulation for EEG Emotion Recognition**.

ASTE jointly models band-specific spectral–spatial EEG representations and raw temporal dynamics through four core components:
- **RDE-SI** (Regularised Differential Entropy Scalp Images): multi-taper spectral estimation with trial-adaptive log regularisation, within-trial smoothing, and Clough–Tocher scalp interpolation.
- **BMSE** (Band-wise Multi-scale Spatial Encoder): intra-band multi-scale spatial filtering followed by cross-band mixing and residual depthwise ConvNeXt-IN blocks.
- **MTAE** (Multi-Scale Temporal Attention Encoder): parallel multi-scale 1D temporal convolutions with factorised linear-complexity temporal attention on raw EEG sequences.
- **DGFM** (Dynamic Gated Frequency Modulation): temporally conditioned channel-wise gain and sample-level gating applied to the spectral–spatial feature map.

For cross-dataset analysis, the repository also provides **BSAT** (Band-Scale Adaptive Transfer), a frozen-model, label-free band-wise statistical recalibration strategy, alongside the bidirectional transductive unsupervised domain adaptation (UDA) workflow.

## Repository Structure

```text
ASTE/
├── configs/
│   ├── deap_within_valence.yaml   # DEAP within-subject valence (5x5 nested CV)
│   ├── deap_within_arousal.yaml   # DEAP within-subject arousal (5x5 nested CV)
│   ├── seed_within.yaml           # SEED within-subject 3-class (5x5 nested CV)
│   ├── seed_iv_within.yaml        # SEED-IV within-subject 4-class (5x5 nested CV)
│   ├── seed_loso.yaml             # SEED 3-session strict LOSO (15 folds/session)
│   ├── deap_to_seed.yaml          # DEAP -> SEED source-only & BSAT evaluation
│   ├── seed_to_deap.yaml          # SEED -> DEAP source-only & BSAT evaluation
│   └── uda/                       # Bidirectional transductive UDA configurations
├── models/                        # ASTE model definitions (SEED/SEED-IV, DEAP, transfer)
├── preprocessing/                 # 62-channel SEED polar electrode coordinates
├── utils/                         # Training runners, normalization, metrics, BSAT, and UDA
├── preprocess.py                  # RDE-SI and time-window tensor construction
├── train.py                       # Unified entry point for within-subject, LOSO, and BSAT
├── train_uda.py                   # Entry point for transductive UDA experiments
├── evaluate.py                    # Evaluation summary reader
├── requirements.txt               # Core Python dependencies
└── constraints-tested.txt         # Tested package versions (Python 3.11)
```

## Installation

Python 3.11 is recommended. From the repository root:

```bash
git clone https://github.com/Gothicsyf/ASTE.git
cd ASTE
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -c constraints-tested.txt
```

> **Note:** To run on CUDA GPUs, install the PyTorch wheel matching your CUDA runtime if needed.

## Data Preparation

Obtain the official preprocessed EEG time-series distributions from their respective providers:
- **SEED**: [https://bcmi.sjtu.edu.cn/home/seed/seed.html](https://bcmi.sjtu.edu.cn/home/seed/seed.html) (200 Hz `Preprocessed_EEG` `.mat` recordings and `label.mat`)
- **SEED-IV**: [https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html](https://bcmi.sjtu.edu.cn/home/seed/seed-iv.html) (200 Hz `eeg_raw_data` session directories `1/`, `2/`, `3/`)
- **DEAP**: [University of Twente publication portal](https://research.utwente.nl/en/publications/deap-a-database-for-emotion-analysis-using-physiological-signals/) (128 Hz `data_preprocessed_python` subject files `s01.dat`–`s32.dat`)

This repository does not redistribute any EEG dataset. The de-identified Private Art-anxiety EEG Dataset described in the paper is not publicly available and may be requested from the corresponding authors subject to institutional approval.

### Build ASTE Input Tensors

```bash
python preprocess.py --dataset deap --input /path/to/data_preprocessed_python --output inputs/deap.pt
python preprocess.py --dataset seed --input /path/to/Preprocessed_EEG --output inputs/seed.pt
python preprocess.py --dataset seed-transfer --input /path/to/Preprocessed_EEG --output inputs/seed_transfer.pt
```

For **SEED-IV**, save the three official 24-trial session label lists from the dataset provider's `ReadMe.txt` as a JSON array of shape `[3, 24]` (integer class IDs `0–3`), then run:

```bash
python preprocess.py --dataset seed-iv --input /path/to/eeg_raw_data --seed-iv-labels /path/to/session_labels.json --output inputs/seed_iv.pt
```

### Preprocessing Summary

- **DEAP**: selects the first 32 EEG channels, applies a third-order zero-phase Butterworth bandstop notch filter around 50 Hz (`49–51 Hz`, configurable via `--notch-hz`), discards the initial 3-s baseline, and retains the 60-s stimulus period. Valence and arousal are binarized as `rating <= 5` (low) vs. `rating > 5` (high). Preprocessing also writes `inputs/deap.ratings.csv` for cross-dataset BSAT evaluation.
- **RDE-SI construction**: each trial is segmented into non-overlapping 1-s windows. Multi-taper PSD is estimated with `K = 5` concentration-weighted DPSS tapers (`NW = 3`). Band powers (half-open frequency bins `[f_low, f_high)`) are log-transformed with a trial-specific offset $\epsilon$ equal to the 2nd percentile of positive band powers within that trial, smoothed over 5 consecutive windows within the trial, and projected onto a `32 × 32` scalp grid via Clough–Tocher interpolation (62-channel polar montage for SEED/SEED-IV; MNE `biosemi32` for DEAP; 32 name-matched electrodes for cross-dataset transfer).
- **Normalisation**: min–max normalisation is used for SEED and SEED-IV within-subject experiments, and z-score standardisation is used for DEAP within-subject, SEED LOSO, and cross-dataset transfer. In all protocols, normalisation statistics are fitted exclusively on the training partition and applied unchanged to validation and test/target inputs.

| Dataset / Protocol | Spectral electrodes | Frequency bands (Hz) | Time samples / 1-s window |
| --- | ---: | --- | ---: |
| SEED within-subject / LOSO and SEED-IV | 62 | 1–4, 4–8, 8–14, 14–31, 31–50 | 200 |
| DEAP within-subject | 32 | 4–8, 8–14, 14–20, 20–31, 31–45 | 128 |
| SEED for cross-dataset transfer (`seed-transfer`) | 32 (name-matched to DEAP) | 4–8, 8–14, 14–20, 20–31, 31–45 | 200 (resampled to 128 in loader) |

## Training

All YAML-configured experiments can be validated without launching training via `--print-command` (e.g., `python train.py --config configs/seed_within.yaml --print-command`). Output directories must be empty to prevent accidental overwriting.

### Subject-Dependent and SEED LOSO Protocols

```bash
# Subject-dependent (trial-level 5x5 nested stratified group CV)
python train.py --config configs/deap_within_valence.yaml
python train.py --config configs/deap_within_arousal.yaml
python train.py --config configs/seed_within.yaml
python train.py --config configs/seed_iv_within.yaml

# Subject-independent (3-session strict SEED LOSO, 15 folds per session)
python train.py --config configs/seed_loso.yaml
```

- **Within-subject**: windows are grouped by complete trial independently per DEAP participant or SEED/SEED-IV participant–session block. An outer 5-fold stratified group split (`seed = 3407`) defines held-out test trials, and fold 0 of an inner 5-fold stratified group split (`seed = 3407 + 1000 + outer_fold`) defines validation trials. Checkpoints are selected by validation accuracy with early stopping (patience 20 for SEED/SEED-IV, 60 for DEAP).
- **SEED LOSO**: runs 15 folds independently for each of the three SEED sessions (`seed = 42`). For held-out test participant *i*, the next participant in cyclic order serves as validation and the remaining 13 form the training set. Checkpoints are selected by minimum validation loss (patience 20, max 100 epochs).

### Cross-Dataset Transfer (Source-Only, BSAT, and Main UDA)

**1. Source-only training and frozen-model BSAT evaluation**

Evaluates strict source-only transfer ($\lambda_f = 0$) and frozen-model BSAT recalibration across $\lambda_f \in \{0.25, 0.50, 0.75, 1.00\}$ using AdamW (`lr = 2.5e-4`, `weight_decay = 1e-4`; `batch_size = 128, epochs = 6` for DEAP → SEED; `batch_size = 512, epochs = 50` for SEED → DEAP):

```bash
python train.py --config configs/deap_to_seed.yaml
python train.py --config configs/seed_to_deap.yaml
```

**2. Main transductive UDA experiments**

```bash
# DEAP -> SEED
python train_uda.py --config configs/uda/deap_to_seed.json

# SEED -> DEAP (stage-0 source initialization, stage-1 adaptation, full ASTE UDA)
python train_uda.py --config configs/uda/seed_stage0.json
python train_uda.py --config configs/uda/seed_stage1.json
python train_uda.py --config configs/uda/seed_to_deap.json
```

Both full UDA stages use AdamW (`lr = 2.5e-4`, `weight_decay = 1e-4`, `batch_size = 512`, `50` epochs), class-specific pseudo-label thresholds (`0.78 / 0.60`), margin `0.04`, pseudo-label loss weight `0.6`, EMA prototype alignment (`weight = 0.04`, `EMA = 0.95`, 10-epoch ramp), and target compactness (`0.02`). Checkpoints are selected exclusively by source-validation accuracy (using lower validation loss for ties), after which the frozen checkpoint is evaluated on the target domain. An optional initialization checkpoint can be passed via `--init-checkpoint /path/to/checkpoint.pt`.

## Evaluation

Use `evaluate.py` to inspect the saved metrics for any within-subject, LOSO, BSAT, or UDA run:

```bash
python evaluate.py --run-dir outputs/seed_within
python evaluate.py --run-dir outputs/seed_loso
python evaluate.py --run-dir outputs/deap_to_seed
python evaluate.py --run-dir outputs/uda/deap_to_seed
```

## Summary of Reported Results

| Protocol | Dataset / Direction | Acc. (%) | BAcc. (%) | Macro-F1 (%) |
| --- | --- | ---: | ---: | ---: |
| Subject-dependent | SEED (3-class) | 96.72 ± 3.63 | 96.93 | 95.35 |
| Subject-dependent | SEED-IV (4-class) | 90.47 | — | — |
| Subject-dependent | DEAP-Valence | 96.67 ± 4.05 | 96.44 | 95.53 |
| Subject-dependent | DEAP-Arousal | 96.01 ± 4.21 | 95.21 | 93.98 |
| Strict LOSO (3-session avg.) | SEED (15 participants) | 58.45 ± 6.05 | 58.06 ± 6.00 | 54.54 ± 6.53 |
| Cross-dataset (source-only) | DEAP → SEED | 71.17 ± 8.40 | 64.73 ± 13.34 | 61.14 ± 15.59 |
| Cross-dataset (main UDA) | DEAP → SEED | 71.13 ± 7.96 | 63.57 ± 13.20 | 60.00 ± 15.96 |
| Cross-dataset (source-only) | SEED → DEAP | 54.01 ± 7.43 | 50.22 ± 3.58 | 43.49 ± 6.03 |
| Cross-dataset (main UDA) | SEED → DEAP | 51.42 ± 8.55 | 49.42 ± 1.72 | 36.50 ± 5.17 |

*BSAT post-hoc sensitivity peak (frozen source model): 72.46% Acc. at $\lambda_f = 0.25$ for DEAP → SEED and 55.77% Acc. at $\lambda_f = 0.75$ for SEED → DEAP.*

## Acknowledgements

The authors acknowledge the High-Performance Computing Public Service Platform of Shanghai Dianji University for providing computational resources.

## Citation

If you find this code useful in your research, please cite our paper (citation metadata are also provided in [`CITATION.cff`](CITATION.cff), and the archived release is available on Zenodo at [https://doi.org/10.5281/zenodo.22282693](https://doi.org/10.5281/zenodo.22282693)):

```bibtex
@article{huang2026aste,
  title   = {Adaptive spectral--temporal encoding with dynamic frequency modulation for EEG emotion recognition},
  author  = {Huang, Jianwei and Liu, Xiang and Han, Can and Sun, Yifeng and Xu, Hailun and Gao, Chenglong and Zhou, Zhiyong},
  year    = {2026},
  note    = {Code available at https://github.com/Gothicsyf/ASTE (DOI: 10.5281/zenodo.22282693)}
}
```

## License

This project is released under the MIT License. See [`LICENSE`](LICENSE) for details.
