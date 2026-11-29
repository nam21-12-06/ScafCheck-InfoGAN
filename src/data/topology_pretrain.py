"""Generates synthetic topology fields for generator pretraining."""

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from tqdm import tqdm

def _smooth_binary_field(rng: np.random.RandomState, size: int) -> np.ndarray:

    field = rng.rand(size, size).astype(np.float32)
    for _ in range(3):
        scale = int(rng.randint(max(4, size // 32), max(8, size // 8)))
        coarse = rng.rand(size // scale + 1, size // scale + 1).astype(np.float32)
        coarse_up = np.repeat(np.repeat(coarse, scale, axis=0), scale, axis=1)
        field = 0.65 * field + 0.35 * coarse_up[:size, :size]

    thresh = float(rng.uniform(0.35, 0.65))
    field = (field - thresh) * 8.0
    field = 1.0 / (1.0 + np.exp(-field))


    bar_y = rng.randint(size // 4, 3 * size // 4)
    bar_h = max(2, size // 16)
    field[bar_y - bar_h:bar_y + bar_h, :] = np.maximum(field[bar_y - bar_h:bar_y + bar_h, :], 0.85)

    return field.astype(np.float32)

class TopologyPretrainDataset(Dataset):
    def __init__(self, n_samples: int = 2000, image_size: int = 256, seed: int = 42, pregenerate: bool = True):
        self.n_samples = n_samples
        self.image_size = image_size
        self.seed = seed
        self.data = None

        if pregenerate:
            print(f"Pre-generating {n_samples} synthetic topology samples ({image_size}x{image_size})...")
            samples = []
            for idx in tqdm(range(n_samples), desc="Generating topology fields", leave=False):
                rng = np.random.RandomState(seed + idx * 9973)
                arr = _smooth_binary_field(rng, image_size)
                arr = arr[None, ...] * 2.0 - 1.0
                samples.append(arr)
            self.data = torch.from_numpy(np.stack(samples, axis=0)).float()

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        if self.data is not None:
            return self.data[idx]
        rng = np.random.RandomState(self.seed + idx * 9973)
        arr = _smooth_binary_field(rng, self.image_size)
        arr = arr[None, ...] * 2.0 - 1.0
        return torch.from_numpy(arr).float()

def build_pretrain_dataloader(n_samples: int = 2000, image_size: int = 256, batch_size: int = 16, seed: int = 42) -> DataLoader:
    ds = TopologyPretrainDataset(n_samples=n_samples, image_size=image_size, seed=seed, pregenerate=True)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=True)
