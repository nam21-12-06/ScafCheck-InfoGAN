"""Loads scaffold images and labels for configured data splits."""

import csv
import json
import math
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from .preprocessing import load_canonical_density
from .geometry_split import validate_geometry_split


class BoneScaffoldDataset(Dataset):


    def __init__(
        self,
        csv_path: str,
        image_dir: str,
        image_size: int = 128,
        split: str = "train",
        val_frac: float = 0.2,
        seed: int = 42,
        augment: bool = True,
        split_manifest: str | dict | None = None,
    ):
        self.image_size = image_size
        self.augment = augment and (split == "train")
        self.split = split
        if split not in {"train", "val", "test", "all"}:
            raise ValueError(f"Unknown split: {split}")


        csv_path = Path(csv_path)
        image_dir = Path(image_dir)

        canonical_csv = Path("data/canonical_dataset/labels_kc.csv")
        canonical_img_dir = Path("data/canonical_dataset/images")

        if (not csv_path.exists() or csv_path.parent == Path("data")) and canonical_csv.exists():
            csv_path = canonical_csv
        if (not image_dir.exists() or image_dir.parent == Path("data")) and canonical_img_dir.exists():
            image_dir = canonical_img_dir


        all_rows: List[dict] = []
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                all_rows.append(row)


        members = None
        if split_manifest:
            if isinstance(split_manifest, dict):
                manifest = split_manifest
            else:
                with Path(split_manifest).open(encoding="utf-8") as stream:
                    manifest = json.load(stream)
            validate_geometry_split(manifest, [r["image_id"] for r in all_rows])
            if split != "all":
                members = set(manifest[split])
        elif split == "test":
            raise ValueError("Test partition requires an explicit split_manifest")


        rng = np.random.RandomState(seed)
        perm = rng.permutation(len(all_rows))
        n_val = max(1, int(round(len(all_rows) * val_frac)))
        val_set = set(perm[:n_val].tolist())


        selected: List[dict] = []
        for i, row in enumerate(all_rows):
            if split == "all":
                selected.append(row)
            elif members is not None:
                if row["image_id"] in members:
                    selected.append(row)
            elif split == "val" and (i in val_set):
                selected.append(row)
            elif split == "train" and (i not in val_set):
                selected.append(row)


        self.samples: List[Tuple[Path, dict]] = []
        self._cache: List[np.ndarray] = []

        for row in selected:
            img_path = image_dir / row["image_id"]
            if not img_path.exists():
                img_path = image_dir / Path(row["image_id"]).name

            compliance_raw = float(row["compliance"])
            labels = {
                "compliance_log":  -math.log10(compliance_raw),
                "permeability_kc": float(row["permeability"]),
                "porosity":        float(row["porosity"]),
                "volume_fraction": float(row["volume_fraction"]),
                "load_angle":      float(row["load_angle"]),
                "weight_w":        float(row.get("weight_w", 0.0)),
                "image_id":        row["image_id"],
            }
            self.samples.append((img_path, labels))


            npy_path = image_dir.parent / "density" / f"{img_path.stem}.npy"
            arr = None
            if npy_path.exists():
                try:
                    arr = load_canonical_density(npy_path)
                except (OSError, ValueError, EOFError) as exc:
                    warnings.warn(
                        f"Cannot read canonical density {npy_path}: {exc}. "
                        f"Falling back to canonical PNG {img_path} (8-bit precision).",
                        RuntimeWarning, stacklevel=2,
                    )
            if arr is not None:
                if arr.shape[0] != self.image_size or arr.shape[1] != self.image_size:
                    pil_img = Image.fromarray((arr * 255.0).astype(np.uint8))
                    pil_img = pil_img.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
                    arr = np.asarray(pil_img, dtype=np.float32) / 255.0
            else:
                with Image.open(img_path) as image:
                    image = image.convert("L")
                    if image.size != (self.image_size, self.image_size):
                        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
                    arr = np.asarray(image, dtype=np.float32) / 255.0
            self._cache.append(arr)


    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        img_path, labels = self.samples[idx]
        arr = self._cache[idx].copy()


        if self.augment:
            if np.random.rand() < 0.5:
                arr = arr[:, ::-1].copy()
            if np.random.rand() < 0.5:
                arr = arr[::-1, :].copy()


        tensor = torch.from_numpy(arr[None, ...].copy()).float()
        tensor = tensor * 2.0 - 1.0

        factors = torch.tensor(
            [labels["volume_fraction"], labels["load_angle"] / 45.0, labels["weight_w"]],
            dtype=torch.float32,
        )

        return {
            "image":           tensor,
            "compliance_log":  torch.tensor(labels["compliance_log"],  dtype=torch.float32),
            "permeability_kc": torch.tensor(labels["permeability_kc"], dtype=torch.float32),
            "porosity":        torch.tensor(labels["porosity"],        dtype=torch.float32),
            "volume_fraction": torch.tensor(labels["volume_fraction"], dtype=torch.float32),
            "load_angle":      torch.tensor(labels["load_angle"],      dtype=torch.float32),
            "weight_w":        torch.tensor(labels["weight_w"],        dtype=torch.float32),
            "factors":         factors,
            "image_id":        labels["image_id"],
        }


def build_dataloader(
    csv_path: str,
    image_dir: str,
    image_size: int = 128,
    batch_size: int = 16,
    split: str = "train",
    val_frac: float = 0.2,
    seed: int = 42,
    num_workers: int = 0,
    augment: bool = False,
    split_manifest: str | dict | None = None,
) -> DataLoader:

    ds = BoneScaffoldDataset(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=image_size,
        split=split,
        val_frac=val_frac,
        seed=seed,
        augment=augment and (split == "train"),
        split_manifest=split_manifest,
    )
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=num_workers,
        drop_last=(split == "train"),
    )

