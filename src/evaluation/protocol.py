"""Evaluates generated scaffold geometry, novelty, and code recovery."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from src.utils.metrics import _largest_cc_fraction, _spans, compute_mig

SCHEMA_VERSION = "ci_eval_v1"


@dataclass(frozen=True)
class LatentTuple:
    z: np.ndarray
    cat: np.ndarray
    cont: np.ndarray
    seed: int

    @property
    def sha256(self) -> str:
        digest = hashlib.sha256()
        for arr in (self.z, self.cat, self.cont):
            digest.update(np.ascontiguousarray(arr).tobytes())
        return digest.hexdigest()

    def save(self, path: Path) -> None:
        np.savez_compressed(path, z=self.z, cat=self.cat, cont=self.cont, seed=self.seed)


def make_latents(n: int, z_dim: int, c_cat: int, c_cont: int, seed: int) -> LatentTuple:

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, z_dim)).astype(np.float32)
    cat = rng.integers(0, c_cat, size=n).astype(np.int64)
    cont = rng.uniform(-1.0, 1.0, size=(n, c_cont)).astype(np.float32)
    return LatentTuple(z=z, cat=cat, cont=cont, seed=seed)


@torch.no_grad()
def generate(G, D, Q, latents: LatentTuple, *, batch_size: int, device: torch.device):

    rhos, cat_pred, cont_pred = [], [], []
    for start in range(0, len(latents.cat), batch_size):
        sl = slice(start, start + batch_size)
        z = torch.from_numpy(latents.z[sl]).to(device)
        cat = torch.from_numpy(latents.cat[sl]).to(device)
        cont = torch.from_numpy(latents.cont[sl]).to(device)
        cat_oh = F.one_hot(cat, num_classes=G.c_cat).float()
        x = G(z, cat_oh, cont)
        _, feat = D(x)
        logits, mu, _ = Q(feat)
        rhos.append(((x + 1.0) * 0.5).clamp(0.0, 1.0).cpu())
        cat_pred.append(logits.argmax(1).cpu().numpy())
        cont_pred.append(mu.cpu().numpy())
    return torch.cat(rhos), np.concatenate(cat_pred), np.concatenate(cont_pred)


GEOMETRY_COLUMNS = (
    "solid_fraction", "largest_cc_fraction", "solid_opening_removed", "pore_opening_removed",
    "passes_strut_2px", "passes_pore_2px",
    "solid_span_axis0", "pore_span_axis1", "validity_morphology", "validity_strict",
    "physical_proxy_valid",
)


MIN_FEATURE_TOLERANCE = 1e-3


def _opening_removed(mask: np.ndarray, size_px: int) -> float:
    from scipy.ndimage import binary_opening

    if not mask.any():
        return 1.0
    opened = binary_opening(mask, structure=np.ones((size_px, size_px), dtype=bool))
    return float((mask & ~opened).sum() / mask.sum())


def per_sample_geometry(rho: torch.Tensor, *, threshold: float = 0.5, cc_min: float = 0.75,
                        min_feature_px: int = 2, anchor_frac: float = 0.25,
                        solid_range=(0.05, 0.95),
                        feature_tolerance: float = MIN_FEATURE_TOLERANCE) -> List[Dict[str, float]]:


    records = []
    for sample in rho.detach().cpu().numpy()[:, 0]:
        solid = sample >= threshold
        frac = float(solid.mean())
        in_range = solid_range[0] <= frac <= solid_range[1]
        cc = _largest_cc_fraction(solid) if solid.any() else 0.0
        solid_removed = _opening_removed(solid, min_feature_px)
        pore_removed = _opening_removed(~solid, min_feature_px)
        strut = solid_removed <= feature_tolerance
        pore = pore_removed <= feature_tolerance
        solid_span = _spans(solid, 0, anchor_frac)
        pore_span = _spans(~solid, 1, anchor_frac)
        morph = bool(in_range and cc >= cc_min)
        strict = bool(in_range and cc >= cc_min and strut and pore)
        records.append({
            "solid_fraction": frac, "largest_cc_fraction": float(cc),
            "solid_opening_removed": solid_removed, "pore_opening_removed": pore_removed,
            "passes_strut_2px": float(strut), "passes_pore_2px": float(pore),
            "solid_span_axis0": float(solid_span), "pore_span_axis1": float(pore_span),
            "validity_morphology": float(morph), "validity_strict": float(strict),
            "physical_proxy_valid": float(strict and solid_span and pore_span),
        })
    return records


def bootstrap_mean_ci(values: Sequence[float], *, n_boot: int = 2000, seed: int = 0,
                      alpha: float = 0.05) -> Dict[str, Optional[float]]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"mean": None, "ci_low": None, "ci_high": None, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    boots = x[idx].mean(axis=1)
    return {"mean": float(x.mean()), "ci_low": float(np.quantile(boots, alpha / 2)),
            "ci_high": float(np.quantile(boots, 1 - alpha / 2)), "n": int(x.size)}


def q_mig(cat_true, cat_pred, cont_true, cont_pred, *, n_bins: int = 20, shuffle_seed: int = 42):

    factors = np.concatenate([cat_true[:, None].astype(float), cont_true], axis=1)
    codes = np.concatenate([cat_pred[:, None].astype(float), cont_pred], axis=1)
    mig, shuffled, _ = compute_mig(codes, factors, n_bins=n_bins, shuffle_seed=shuffle_seed)
    return float(mig), float(shuffled)


def q_recovery(cat_true, cat_pred, cont_true, cont_pred, *, n_bins: int = 20, shuffle_seed: int = 42,
               repeat_migs: Sequence[float] = ()) -> Dict[str, object]:


    mig, shuffled = q_mig(cat_true, cat_pred, cont_true, cont_pred, n_bins=n_bins, shuffle_seed=shuffle_seed)
    reps = np.asarray([mig, *repeat_migs], dtype=float)
    r2 = []
    for j in range(cont_true.shape[1]):
        den = float(((cont_true[:, j] - cont_true[:, j].mean()) ** 2).sum())
        num = float(((cont_true[:, j] - cont_pred[:, j]) ** 2).sum())
        r2.append(1.0 - num / den if den > 1e-12 else None)
    return {
        "q_mig": mig, "q_mig_shuffle_baseline": shuffled, "q_mig_n_bins": n_bins,
        "q_mig_over_latent_tuples": {"n_tuples": int(reps.size), "mean": float(reps.mean()),
                                     "std": float(reps.std(ddof=1)) if reps.size > 1 else None,
                                     "min": float(reps.min()), "max": float(reps.max())},
        "cat_recovery_accuracy": float((cat_true == cat_pred).mean()),
        "cont_recovery_r2": r2,
    }


def unique_topology_pixel_ratio(rho: torch.Tensor, threshold: float = 0.5,
                                difference_threshold: float = 0.01) -> float:

    masks = rho.detach().cpu().numpy()[:, 0] >= threshold
    reps: List[np.ndarray] = []
    for mask in masks:
        if all(float(np.mean(mask != r)) >= difference_threshold for r in reps):
            reps.append(mask)
    return float(len(reps) / len(masks)) if len(masks) else float("nan")


def nearest_neighbour(query: torch.Tensor, reference: torch.Tensor, *, thumb: int = 16,
                      threshold: float = 0.5) -> Dict[str, np.ndarray]:

    q = F.adaptive_avg_pool2d(query.float(), thumb).flatten(1)
    r = F.adaptive_avg_pool2d(reference.float(), thumb).flatten(1)
    dist = torch.cdist(q, r).square() / q.size(1)
    mse, idx = dist.min(dim=1)
    qb = (query >= threshold).flatten(1).float()
    rb = (reference[idx] >= threshold).flatten(1).float()
    inter = (qb * rb).sum(1)
    union = qb.sum(1) + rb.sum(1) - inter
    iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.ones_like(union))
    return {"mse": mse.numpy(), "index": idx.numpy(), "iou": iou.numpy()}


def memorisation_summary(nn: Dict[str, np.ndarray], *, mse_threshold: float = 1e-4,
                         iou_threshold: float = 0.90) -> Dict[str, float]:
    return {
        "thumbnail_mse_mean": float(nn["mse"].mean()),
        "thumbnail_mse_median": float(np.median(nn["mse"])),
        "fraction_thumbnail_mse_below_1e-4": float((nn["mse"] < mse_threshold).mean()),
        "binary_iou_to_nearest_mean": float(nn["iou"].mean()),
        "fraction_iou_to_nearest_at_least_0.90": float((nn["iou"] >= iou_threshold).mean()),
        "distinct_training_images_matched": int(len(np.unique(nn["index"]))),
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=False, default=_json_default), encoding="utf-8")


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(type(obj))
