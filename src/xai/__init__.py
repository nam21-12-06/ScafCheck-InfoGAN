"""Exposes latent analysis and visualization utilities."""

import os
import math
import tempfile
from pathlib import Path


def validate_sampling(n_samples, batch_size):
    if n_samples < 2 or batch_size < 1:
        raise ValueError("n_samples must be >= 2 and batch_size must be >= 1")


def validate_permeability_stats(mean, std):
    if mean is None or std is None or not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
        raise ValueError("Surrogate requires finite perm_mean and positive perm_std from training")
    return float(mean), float(std)


def conditioning_factors(values, n_factors=3, device=None, angle_degrees=False):
    import torch
    if n_factors == 0:
        return None
    if n_factors != 3:
        raise ValueError("Supported surrogate metadata layouts: 0 or 3 factors")
    factors = torch.as_tensor(values, dtype=torch.float32, device=device).clone()
    if factors.shape != (3,) or not torch.isfinite(factors).all():
        raise ValueError("surrogate_factors must contain three finite values: VF, angle, weight")
    if angle_degrees:
        factors[1] /= 45.0
    return factors


def check_outputs(paths, overwrite=False):
    for path in map(Path, paths):
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite or another output path.")


def write_output(path, writer, overwrite=False):
    path = Path(path)
    check_outputs([path], overwrite)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.stem}_", suffix=path.suffix, dir=path.parent)
    os.close(descriptor)
    try:
        writer(Path(temporary))
        if overwrite:
            os.replace(temporary, path)
        else:
            os.link(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def save_figure(figure, path, overwrite=False, **kwargs):
    write_output(path, lambda temporary: figure.savefig(temporary, **kwargs), overwrite)


def traversal_paths(output_dir, c_cont):
    out = Path(output_dir)
    return [out / f"traversal_cont_{i}.png" for i in range(c_cont)] + [
        out / "traversal_cat.png", out / "traversal_properties.csv"]


from .traversal import (
    generate_traversal,
    save_traversal,
    latent_traversal,
)

__all__ = [
    "generate_traversal",
    "save_traversal",
    "latent_traversal",
]
