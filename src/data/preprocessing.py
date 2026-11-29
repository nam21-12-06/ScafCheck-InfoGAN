"""Canonicalizes scaffold density images and preprocessing metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image


CANONICAL_FORMAT_VERSION = "2.0.0"

_RESAMPLE = {
    "bilinear": Image.Resampling.BILINEAR,
    "bicubic": Image.Resampling.BICUBIC,
    "lanczos": Image.Resampling.LANCZOS,
    "nearest": Image.Resampling.NEAREST,
}


@dataclass(frozen=True)
class DensityPreprocessingSpec:


    source_solid_is_bright: bool = True
    crop_xyxy: tuple[int, int, int, int] = (54, 54, 970, 970)
    image_size: int = 128
    resize_filter: Literal["bilinear", "bicubic", "lanczos", "nearest"] = "bilinear"
    roi_status: str = "heuristic_raster_proxy_pending_comsol_domain_confirmation"

    def as_dict(self) -> dict:
        return asdict(self)


def _validate_spec(spec: DensityPreprocessingSpec, source_size: tuple[int, int]) -> None:
    left, top, right, bottom = spec.crop_xyxy
    width, height = source_size
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(
            f"crop {spec.crop_xyxy} is outside source dimensions {source_size}"
        )
    if spec.image_size < 8 or spec.image_size & (spec.image_size - 1):
        raise ValueError("image_size must be a power of two and at least 8")
    if spec.resize_filter not in _RESAMPLE:
        raise ValueError(f"unknown resize filter {spec.resize_filter!r}")


def load_density_png(path: str | Path, spec: DensityPreprocessingSpec) -> np.ndarray:


    path = Path(path)
    with Image.open(path) as image:
        image = image.convert("L")
        _validate_spec(spec, image.size)
        image = image.crop(spec.crop_xyxy)
        image = image.resize((spec.image_size, spec.image_size), _RESAMPLE[spec.resize_filter])
        rho = np.asarray(image, dtype=np.float32) / 255.0
    if not spec.source_solid_is_bright:
        rho = 1.0 - rho
    return np.ascontiguousarray(np.clip(rho, 0.0, 1.0), dtype=np.float32)


def load_canonical_density(path: str | Path) -> np.ndarray:


    rho = np.load(Path(path), allow_pickle=False)
    if rho.ndim != 2:
        raise ValueError(f"canonical density must be 2-D, got shape {rho.shape}")
    if not np.isfinite(rho).all() or rho.min() < -1e-6 or rho.max() > 1.0 + 1e-6:
        raise ValueError("canonical density contains values outside finite [0, 1]")
    return np.ascontiguousarray(np.clip(rho, 0.0, 1.0), dtype=np.float32)


def density_summary(rho: np.ndarray, threshold: float = 0.5) -> dict[str, float]:


    rho = np.asarray(rho, dtype=np.float32)
    solid_binary = rho >= float(threshold)
    return {
        "solid_fraction_density": float(rho.mean()),
        "porosity_density": float(1.0 - rho.mean()),
        "solid_fraction_threshold_0_5": float(solid_binary.mean()),
        "porosity_threshold_0_5": float(1.0 - solid_binary.mean()),
    }
