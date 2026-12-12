"""Construct ASTE tensors from the providers' preprocessed EEG time series."""
import argparse
import csv
import json
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import pickle
import re

import numpy as np
from scipy import signal
from scipy.fft import rfft, rfftfreq
from scipy.interpolate import CloughTocher2DInterpolator
from scipy.io import loadmat
from scipy.spatial import Delaunay
import torch

from preprocessing.seed_montage import DATASET_POLAR_62
from utils.transfer.data_bridge import SEED_CHANNELS_62

DEAP_CHANNELS = "Fp1 AF3 F3 F7 FC5 FC1 C3 T7 CP5 CP1 P3 P7 PO3 O1 Oz Pz Fp2 AF4 Fz F4 F8 FC6 FC2 Cz C4 T8 CP6 CP2 P4 P8 PO4 O2".split()
COMMON = [(4, 8), (8, 14), (14, 20), (20, 31), (31, 45)]
SEED = [(1, 4), (4, 8), (8, 14), (14, 31), (31, 50)]


def grid(dataset, names):
    if dataset == "deap":
        from mne.channels import make_standard_montage
        positions = make_standard_montage("biosemi32").get_positions()["ch_pos"]
        xy = np.array([positions[n][:2] for n in names])
        xy /= np.abs(xy).max()
    else:
        angle, radius = np.array([DATASET_POLAR_62[n.upper()] for n in names]).T
        xy = np.column_stack((np.sin(np.deg2rad(angle)), np.cos(np.deg2rad(angle))))
        xy *= (radius / radius.max())[:, None]
    return Delaunay((1 + xy * [1, -1]) * 15.5)


@lru_cache(maxsize=2)
def taper_bank(fs):
    tapers, weights = signal.windows.dpss(fs, 3, Kmax=5, return_ratios=True)
    return tapers.astype(np.float32), weights / weights.sum()


def encode_trial(eeg, fs, spectral_indices, bands, triangulation):
    count = eeg.shape[1] // fs
    if not count or not np.isfinite(eeg).all():
        raise ValueError("Expected finite EEG and at least one full second per trial")
    time = np.ascontiguousarray(eeg[:, :count * fs].reshape(-1, count, fs).transpose(1, 0, 2), dtype=np.float32)
    x = time[:, spectral_indices]
    tapers, weights = taper_bank(fs)
    power = sum(w * np.abs(rfft(x * taper)) ** 2 for taper, w in zip(tapers, weights)) / (fs * fs / 2)
    hz = rfftfreq(fs, 1 / fs)
    band_power = np.stack([power[..., (hz >= lo) & (hz < hi)].sum(-1) for lo, hi in bands], axis=1)
    positive = band_power[band_power > 0]
    rde = np.log(band_power + (np.quantile(positive, .02) if positive.size else 1e-12))
    if count >= 5:
        rde = signal.convolve(rde, np.ones((5, 1, 1)) / 5, mode="same", method="direct")
    yy, xx = np.mgrid[:32, :32]
    maps = CloughTocher2DInterpolator(triangulation, rde.transpose(2, 0, 1), fill_value=0)(xx, yy)
    return torch.from_numpy(time), torch.from_numpy(np.ascontiguousarray(maps.transpose(2, 3, 0, 1), dtype=np.float32))


def seed_trials(root):
    labels = loadmat(root / "label.mat")["label"].ravel()
    files = sorted(p for p in root.glob("*.mat") if re.fullmatch(r"\d+_\d{8}", p.stem))
    # Assign deterministic numeric subject IDs (1..15) in sorted file order.
    subject_ids = {name: i for i, name in enumerate(dict.fromkeys(p.stem.split("_")[0] for p in files), 1)}
    visits = defaultdict(int)
    for path in sorted(files, key=lambda p: tuple(reversed(p.stem.split("_")))):
        original, date = path.stem.split("_")
        subject = str(subject_ids[original])
        visits[subject] += 1
        mat = loadmat(path)
        trials = {int(m[1]): v for k, v in mat.items() if (m := re.fullmatch(r".*eeg(\d+)", k, re.I))}
        if set(trials) != set(range(1, len(labels) + 1)):
            raise ValueError(f"Trial keys and label.mat disagree in {path}")
        for number, eeg in sorted(trials.items(), key=lambda pair: f"trial{pair[0]}.npz"):
            label = int(labels[number - 1])
            if label not in (-1, 0, 1) or eeg.shape[0] != 62:
                raise ValueError(f"Invalid SEED label or channel count in {path}")
            yield subject, str(visits[subject]), number, eeg, label + 1, (original, date)


def deap_trials(root, notch):
    sos = signal.butter(3, notch, fs=128, btype="bandstop", output="sos")
    for path in sorted(root.glob("s[0-9][0-9].dat")):
        with path.open("rb") as handle:
            record = pickle.load(handle, encoding="latin1")
        if len(record["data"]) != len(record["labels"]):
            raise ValueError(f"Trial and rating counts disagree in {path}")
        for number, (trial, ratings) in enumerate(zip(record["data"], record["labels"]), 1):
            if trial.shape[0] < 32 or trial.shape[1] != 63 * 128:
                raise ValueError(f"Expected a 63-s DEAP trial in {path}")
            valence, arousal = map(float, ratings[:2])
            eeg = signal.sosfiltfilt(sos, trial[:32], axis=-1)[:, 3 * 128:]
            yield path.stem[1:], "1", number, eeg, 2 * int(valence > 5) + int(arousal > 5), valence


def seed_iv_trials(root, labels_path):
    labels = np.asarray(json.loads(labels_path.read_text()))
    if labels.shape != (3, 24) or not np.isin(labels, range(4)).all():
        raise ValueError("Expected three session rows of 24 official SEED-IV class IDs (0–3)")
    for session in (1, 2, 3):
        files = sorted(p for p in (root / str(session)).glob("*.mat") if re.fullmatch(r"\d+_\d{8}", p.stem))
        for path in files:
            subject, date = path.stem.split("_")
            mat = loadmat(path)
            trials = {int(m[1]): v for k, v in mat.items() if (m := re.fullmatch(r".*eeg(\d+)", k, re.I))}
            if set(trials) != set(range(1, 25)):
                raise ValueError(f"Expected 24 EEG trials in {path}")
            for number, eeg in sorted(trials.items()):
                if eeg.shape[0] != 62:
                    raise ValueError(f"Expected 62 EEG channels in {path}")
                label = int(labels[session - 1, number - 1])
                yield subject, str(session), number, eeg, label, (subject, date)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", choices=("deap", "seed", "seed-transfer", "seed-iv"), required=True)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--notch-hz", nargs=2, type=float, default=(49, 51))
    ap.add_argument("--seed-iv-labels", type=Path, help="JSON array from the provider's three session label lists")
    args = ap.parse_args()
    deap = args.dataset == "deap"
    fs = 128 if deap else 200
    names = DEAP_CHANNELS if deap else SEED_CHANNELS_62
    within_seed = args.dataset in ("seed", "seed-iv")
    spectral = SEED_CHANNELS_62 if within_seed else DEAP_CHANNELS
    indices = [[n.upper() for n in names].index(c.upper()) for c in spectral]
    triangulation = grid(args.dataset, spectral)
    bands = SEED if within_seed else COMMON
    trials = deap_trials(args.input, args.notch_hz) if deap else seed_trials(args.input)
    if args.dataset == "seed-iv":
        if args.seed_iv_labels is None:
            ap.error("--seed-iv-labels is required for SEED-IV")
        trials = seed_iv_trials(args.input, args.seed_iv_labels)
    times, images, labels, subjects, sessions, numbers, keys, ratings = [], [], [], [], [], [], [], []
    origins = {}
    for subject, session, number, eeg, label, extra in trials:
        time, image = encode_trial(eeg, fs, indices, bands, triangulation)
        times.append(time)
        images.append(image)
        key = f"{subject}__{session}__{number:02d}" if deap else f"{subject}__{extra[1]}__{number}"
        for target, value in ((labels, label), (subjects, subject), (sessions, session),
                              (numbers, str(number)), (keys, key)):
            target.extend([value] * len(time))
        if deap:
            ratings.append((subject, number, extra))
        else:
            origins[f"{subject}__{session}"] = extra
    if not times:
        raise ValueError(f"No {args.dataset} recordings found in {args.input}")
    payload = dict(time_windows=torch.cat(times), freq_imgs=torch.cat(images), channel_names=names,
                   meta=dict(dataset=args.dataset, bands=bands, spectral_channels=spectral,
                             source_subject_and_date=origins, notch_hz=args.notch_hz if deap else None))
    for branch in ("freq", "time"):
        for key, values in (("labels", torch.tensor(labels)), ("subjects", subjects), ("sessions", sessions),
                            ("trials", numbers), ("trial_keys", keys)):
            payload[f"{branch}_{key}"] = values
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    if deap:
        with args.output.with_suffix(".ratings.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(("Participant_id", "Trial", "Valence"))
            writer.writerows(ratings)


if __name__ == "__main__":
    main()
