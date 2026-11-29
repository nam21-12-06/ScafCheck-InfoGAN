"""Computes scalar model and geometry metrics."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_opening, uniform_filter, label as ndlabel
from scipy.spatial.distance import pdist
from sklearn.metrics import mutual_info_score


def _largest_cc_fraction(mask: np.ndarray) -> float:

    if mask.sum() == 0:
        return 0.0
    labelled, n = ndlabel(mask)
    if n == 0:
        return 0.0
    sizes = np.bincount(labelled.ravel())
    sizes[0] = 0
    return float(sizes.max()) / float(mask.sum())


def _passes_min_feature(mask: np.ndarray, min_px: int = 2) -> bool:


    if min_px <= 1:
        return bool(mask.any())
    opened = binary_opening(mask, structure=np.ones((min_px, min_px), dtype=bool))
    return bool(mask.any() and np.array_equal(opened, mask))


def _spans(mask: np.ndarray, axis: int, anchor_frac: float = 0.25) -> bool:


    if axis not in (0, 1) or not 0 <= anchor_frac < 0.5:
        raise ValueError("axis must be 0/1 and anchor_frac must be in [0, 0.5)")
    labelled, n = ndlabel(mask)
    if n == 0:
        return False
    band = max(1, round(mask.shape[axis] * anchor_frac))
    a = labelled[:band, :] if axis == 0 else labelled[:, :band]
    b = labelled[-band:, :] if axis == 0 else labelled[:, -band:]
    common = (set(np.unique(a)) & set(np.unique(b))) - {0}
    return bool(common)


def validity_rate(
    rho: torch.Tensor,
    threshold: float = 0.5,
    largest_cc_frac_min: float = 0.75,
    min_strut_px: int = 2,
    solid_frac_min: float = 0.05,
    solid_frac_max: float = 0.95,
) -> Tuple[float, Dict[str, list]]:


    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")

    arr = rho.detach().cpu().numpy()
    valid_count = 0
    details = {
        "is_valid": [],
        "largest_cc": [],
        "passes_strut": [],
        "solid_frac": [],
        "solid_opening_removed_fraction": [],
    }

    for i in range(arr.shape[0]):
        m = arr[i, 0] > threshold
        solid_frac = float(m.mean())
        details["solid_frac"].append(solid_frac)
        opened = binary_opening(m, structure=np.ones((max(1, min_strut_px),) * 2, dtype=bool))
        details["solid_opening_removed_fraction"].append(
            float((m & ~opened).sum() / m.sum()) if m.any() else None
        )

        in_range = solid_frac_min <= solid_frac <= solid_frac_max
        if m.sum() == 0 or not in_range:
            details["largest_cc"].append(0.0)
            details["passes_strut"].append(False)
            details["is_valid"].append(False)
            continue

        frac = _largest_cc_fraction(m)
        thick = _passes_min_feature(m, min_strut_px)
        is_val = in_range and (frac >= largest_cc_frac_min)

        details["largest_cc"].append(frac)
        details["passes_strut"].append(thick)
        details["is_valid"].append(is_val)
        if is_val:
            valid_count += 1

    return float(valid_count / arr.shape[0]), details


def directional_percolation_rate(
    rho: torch.Tensor,
    threshold: float = 0.5,
    solid_axis: int = 0,
    pore_axis: int = 1,
    anchor_frac: float = 0.25,
) -> Tuple[float, Dict[str, object]]:

    arr = rho.detach().cpu().numpy()[:, 0]
    solid_ok: List[bool] = []
    pore_ok: List[bool] = []

    for x in arr:
        solid_ok.append(_spans(x > threshold, solid_axis, anchor_frac))
        pore_ok.append(_spans(x <= threshold, pore_axis, anchor_frac))

    both = np.logical_and(solid_ok, pore_ok)
    return float(np.mean(both)), {
        "solid_percolation": solid_ok,
        "pore_percolation": pore_ok,
        "solid_rate": float(np.mean(solid_ok)),
        "pore_rate": float(np.mean(pore_ok)),
        "both_percolation": both.tolist(),
    }


def opening_feature_statistics(rho: torch.Tensor, threshold: float = 0.5, size_px: int = 2) -> Dict[str, list]:

    if size_px < 1:
        raise ValueError("size_px must be positive")
    result = {"solid_removed_fraction": [], "pore_removed_fraction": []}
    for image in rho.detach().cpu().numpy()[:, 0]:
        for phase, mask in (("solid", image > threshold), ("pore", image <= threshold)):
            opened = binary_opening(mask, structure=np.ones((size_px, size_px), dtype=bool))
            removed = float((mask & ~opened).sum() / mask.sum()) if mask.any() else None
            result[f"{phase}_removed_fraction"].append(removed)
    return result


def manufacturing_validity_rate(
    rho: torch.Tensor,
    threshold: float = 0.5,
    min_strut_px: int = 2,
    min_pore_px: int = 2,
) -> Tuple[float, Dict[str, object]]:

    arr = rho.detach().cpu().numpy()[:, 0]
    passed = []
    for x in arr:
        solid, pore = (x > threshold), (x <= threshold)
        s_ok = _passes_min_feature(solid, min_strut_px)
        p_ok = _passes_min_feature(pore, min_pore_px)
        passed.append(bool(s_ok and p_ok))

    return float(np.mean(passed)), {"passed": passed}


def physics_scorecard(
    rho: torch.Tensor,
    threshold: float = 0.5,
    min_strut_px: int = 2,
    min_pore_px: int = 2,
) -> Dict[str, float]:

    val_rate, _ = validity_rate(rho, threshold=threshold, min_strut_px=min_strut_px)
    _, pd = directional_percolation_rate(rho, threshold=threshold)
    opening = opening_feature_statistics(rho, threshold=threshold, size_px=min_strut_px)
    return {
        "structural_validity_rate": val_rate,
        "solid_load_span_rate": float(pd["solid_rate"]),
        "pore_fluid_span_rate": float(pd["pore_rate"]),
        "solid_opening_removed_fraction": float(np.mean([x for x in opening["solid_removed_fraction"] if x is not None])) if any(x is not None for x in opening["solid_removed_fraction"]) else None,
        "pore_opening_removed_fraction": float(np.mean([x for x in opening["pore_removed_fraction"] if x is not None])) if any(x is not None for x in opening["pore_removed_fraction"]) else None,
    }


def _discretize(arr: np.ndarray, n_bins: int = 10) -> np.ndarray:

    if arr.dtype.kind in "iu":
        return arr.astype(int)
    lo, hi = arr.min(), arr.max()
    if hi - lo < 1e-9:
        return np.zeros_like(arr, dtype=int)
    bins = np.linspace(lo, hi, n_bins + 1)
    return np.clip(np.digitize(arr, bins) - 1, 0, n_bins - 1)


def _entropy_discrete(x: np.ndarray) -> float:

    _, counts = np.unique(x, return_counts=True)
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def compute_mig(
    codes: np.ndarray,
    factors: np.ndarray,
    n_bins: int = 10,
    shuffle_seed: int = 42,
) -> Tuple[float, float, np.ndarray]:


    N, K = codes.shape
    F_ = factors.shape[1]
    if N == 0 or K == 0 or F_ == 0:
        return 0.0, 0.0, np.zeros((F_, K))

    codes_d = np.stack([_discretize(codes[:, k], n_bins) for k in range(K)], axis=1)
    factors_d = np.stack([_discretize(factors[:, f], n_bins) for f in range(F_)], axis=1)

    mi = np.zeros((F_, K))
    for f in range(F_):
        for k in range(K):
            mi[f, k] = mutual_info_score(factors_d[:, f], codes_d[:, k])

    h_factors = np.array([_entropy_discrete(factors_d[:, f]) for f in range(F_)])
    h_factors = np.where(h_factors > 1e-8, h_factors, 1.0)

    gap = []
    for f in range(F_):
        sorted_mi = np.sort(mi[f])[::-1]
        if len(sorted_mi) >= 2:
            g = (sorted_mi[0] - sorted_mi[1]) / h_factors[f]
        else:
            g = sorted_mi[0] / h_factors[f]
        gap.append(max(0.0, g))

    mig = float(np.mean(gap)) if gap else 0.0


    rng = np.random.default_rng(shuffle_seed)
    shuffled_codes_d = rng.permutation(codes_d, axis=0)
    shuffled_gap = []
    for f in range(F_):
        s_mi = [mutual_info_score(factors_d[:, f], shuffled_codes_d[:, k]) for k in range(K)]
        sorted_s_mi = np.sort(s_mi)[::-1]
        if len(sorted_s_mi) >= 2:
            sg = (sorted_s_mi[0] - sorted_s_mi[1]) / h_factors[f]
        else:
            sg = sorted_s_mi[0] / h_factors[f]
        shuffled_gap.append(max(0.0, sg))
    shuffled_mig = float(np.mean(shuffled_gap)) if shuffled_gap else 0.0

    return mig, shuffled_mig, mi


def _extract_pixel_features(rho: torch.Tensor) -> np.ndarray:

    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")
    mean = rho.mean(dim=[1, 2, 3], keepdim=False)
    std = rho.std(dim=[1, 2, 3], keepdim=False)
    grad_x = (rho[..., :, 1:] - rho[..., :, :-1]).abs().mean(dim=[1, 2, 3])
    grad_y = (rho[..., 1:, :] - rho[..., :-1, :]).abs().mean(dim=[1, 2, 3])
    solid_frac = (rho > 0.5).float().mean(dim=[1, 2, 3])
    pooled = F.adaptive_avg_pool2d(rho, 8).flatten(1)

    feats = torch.cat([
        mean.unsqueeze(1),
        std.unsqueeze(1),
        grad_x.unsqueeze(1),
        grad_y.unsqueeze(1),
        solid_frac.unsqueeze(1),
        pooled,
    ], dim=1)
    return feats.detach().cpu().numpy()


def sample_diversity(rho: torch.Tensor) -> float:

    feats = _extract_pixel_features(rho)
    if feats.shape[0] < 2:
        return 0.0
    d = pdist(feats, metric="euclidean")
    return float(d.mean()) if d.size else 0.0


def diversity_ratio(real_rho: torch.Tensor, fake_rho: torch.Tensor) -> float:

    real_div = sample_diversity(real_rho)
    fake_div = sample_diversity(fake_rho)
    if real_div < 1e-12:
        return float("nan")
    return float(fake_div / real_div)


def intra_batch_ssim(rho: torch.Tensor, max_pairs: int = 256, seed: int = 42) -> float:

    if rho.ndim != 4 or rho.size(1) != 1 or rho.size(0) < 2:
        raise ValueError("rho must contain at least two images with shape (B, 1, H, W)")
    if max_pairs < 1:
        raise ValueError("max_pairs must be positive")
    x = rho.detach().cpu().double().numpy()[:, 0]
    if min(x.shape[-2:]) < 7 or not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("SSIM requires finite [0,1] images at least 7x7")
    pairs = np.array(np.triu_indices(len(x), k=1)).T
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(pairs), size=min(max_pairs, len(pairs)), replace=False)
    vals = []
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    for i, j in pairs[selected]:
        a, b = x[i], x[j]
        ma, mb = uniform_filter(a, 7), uniform_filter(b, 7)
        scale = 49.0 / 48.0
        va = scale * (uniform_filter(a * a, 7) - ma * ma)
        vb = scale * (uniform_filter(b * b, 7) - mb * mb)
        cov = scale * (uniform_filter(a * b, 7) - ma * mb)
        ssim_map = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        vals.append(float(ssim_map[3:-3, 3:-3].mean()))
    return float(np.mean(vals))
