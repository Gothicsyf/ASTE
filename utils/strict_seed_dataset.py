from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class FrozenTrainStats:
    freq_mean: torch.Tensor
    freq_std: torch.Tensor
    time_mean: torch.Tensor
    time_std: torch.Tensor


def fit_train_stats(payload: dict, train_indices: Sequence[int], chunk_size: int = 2048) -> FrozenTrainStats:
    indices = torch.as_tensor(list(train_indices), dtype=torch.long)
    if indices.numel() == 0:
        raise ValueError("Training indices are empty")
    freq_sum = torch.zeros((1, 5, 1, 1), dtype=torch.float64)
    freq_sq = torch.zeros_like(freq_sum)
    time_sum = torch.zeros((1, 62, 1), dtype=torch.float64)
    time_sq = torch.zeros_like(time_sum)
    freq_count = 0
    time_count = 0
    for start in range(0, indices.numel(), chunk_size):
        idx = indices[start : start + chunk_size]
        freq = payload["freq_imgs"].index_select(0, idx).double()
        time = payload["time_windows"].index_select(0, idx).double()
        freq_sum += freq.sum(dim=(0, 2, 3), keepdim=True)
        freq_sq += (freq * freq).sum(dim=(0, 2, 3), keepdim=True)
        time_sum += time.sum(dim=(0, 2), keepdim=True)
        time_sq += (time * time).sum(dim=(0, 2), keepdim=True)
        freq_count += int(freq.shape[0] * freq.shape[2] * freq.shape[3])
        time_count += int(time.shape[0] * time.shape[2])
    freq_mean = freq_sum / freq_count
    time_mean = time_sum / time_count
    freq_std = torch.sqrt(torch.clamp(freq_sq / freq_count - freq_mean.square(), min=1e-12))
    time_std = torch.sqrt(torch.clamp(time_sq / time_count - time_mean.square(), min=1e-12))
    return FrozenTrainStats(freq_mean.float(), freq_std.float(), time_mean.float(), time_std.float())


class StrictSeedDataset(Dataset):
    def __init__(self, payload: dict, indices: Sequence[int], stats: FrozenTrainStats, augment_noise: float = 0.0):
        self.payload = payload
        self.indices = [int(i) for i in indices]
        self.stats = stats
        self.augment_noise = float(augment_noise)
        labels = payload["freq_labels"]
        unique = sorted(int(x) for x in torch.unique(labels).tolist())
        if len(unique) != 3:
            raise ValueError(f"Expected three classes, got {unique}")
        self.label_map = {value: idx for idx, value in enumerate(unique)}
        self.subjects = [int(x) for x in payload["freq_subjects"]]
        self.sessions = [str(x) for x in payload["freq_sessions"]]
        self.trial_keys = [str(x) for x in payload["freq_trial_keys"]]

    def __len__(self) -> int:
        return len(self.indices)

    def _neighbor(self, raw_index: int, offset: int) -> int:
        candidate = raw_index + offset
        if candidate < 0 or candidate >= len(self.subjects):
            return raw_index
        if self.subjects[candidate] != self.subjects[raw_index]:
            return raw_index
        if self.sessions[candidate] != self.sessions[raw_index]:
            return raw_index
        if self.trial_keys[candidate] != self.trial_keys[raw_index]:
            return raw_index
        return candidate

    def __getitem__(self, item: int):
        raw_index = self.indices[int(item)]
        frame_indices = [self._neighbor(raw_index, offset) for offset in (-1, 0, 1)]
        freq = self.payload["freq_imgs"][frame_indices].float()
        time = self.payload["time_windows"][raw_index].float()
        freq = (freq - self.stats.freq_mean) / (self.stats.freq_std + 1e-6)
        time = (time - self.stats.time_mean.squeeze(0)) / (self.stats.time_std.squeeze(0) + 1e-6)
        if self.augment_noise > 0:
            freq = freq + torch.randn_like(freq) * self.augment_noise
            time = time + torch.randn_like(time) * self.augment_noise
        label = self.label_map[int(self.payload["freq_labels"][raw_index].item())]
        return freq, time, torch.tensor(label, dtype=torch.long), torch.tensor(raw_index, dtype=torch.long)
