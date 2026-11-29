"""Defines latent-code and geometry alignment losses."""

from __future__ import annotations

import math
from typing import Dict, Literal, Tuple

import torch
import torch.nn.functional as F

from .physics import porosity_from_image, _soft_mask, directional_connectivity_loss


def differentiable_geometry_properties(rho, *, directional_axis=0, directional_anchor_frac=0.25,
                                       connectivity_mode="legacy"):


    if rho.ndim != 4 or rho.size(1) != 1 or rho.size(0) == 0:
        raise ValueError("rho must be nonempty (B,1,H,W)")
    if directional_axis not in (0, 1) or not 0 < directional_anchor_frac <= 0.5:
        raise ValueError("Require axis 0/1 and anchor fraction in (0,0.5]")
    solid = _soft_mask(rho, threshold=0.5, sharpness=15)
    pore = 1 - solid
    solid_eroded = -F.max_pool2d(-solid, 3, stride=1, padding=1)
    pore_eroded = -F.max_pool2d(-pore, 3, stride=1, padding=1)
    dims = (1, 2, 3)
    strut = solid_eroded.sum(dims) / (solid.sum(dims) + 1e-6)
    pore_size = pore_eroded.sum(dims) / (pore.sum(dims) + 1e-6)
    connectivity = -directional_connectivity_loss(
        rho, phase="solid", axis=directional_axis,
        anchor_frac=directional_anchor_frac, iters=64, kernel=5, reduction="none",
        mode=connectivity_mode,
    )
    return torch.stack([strut, pore_size, connectivity], dim=1)


def property_alignment_loss(rho, cont, *, directional_axis=0, directional_anchor_frac=0.25,
                            connectivity_mode="legacy"):

    if cont.ndim != 2 or cont.shape != (rho.size(0), 3):
        raise ValueError("Property alignment requires continuous codes (B,3)")
    props = differentiable_geometry_properties(
        rho, directional_axis=directional_axis,
        directional_anchor_frac=directional_anchor_frac,
        connectivity_mode=connectivity_mode,
    )
    loss, metrics = pairwise_ranking_alignment_loss(props, cont)
    metrics["loss_property_align"] = float(loss.item())
    return loss, metrics


def porosity_target_from_code(
    cont: torch.Tensor,
    code_idx: int = 0,
    p_min: float = 0.40,
    p_max: float = 0.70,
) -> torch.Tensor:


    if not math.isfinite(p_min) or not math.isfinite(p_max) or not 0 <= p_min < p_max <= 1:
        raise ValueError("Porosity bounds must be finite, within [0,1], and p_min strictly less than p_max")
    if not torch.isfinite(cont).all() or cont.numel() == 0:
        raise ValueError("Continuous codes must be nonempty and finite")
    if p_min >= p_max:
        raise ValueError(f"p_min ({p_min}) must be strictly less than p_max ({p_max})")

    if cont.dim() == 1:
        c = cont
    elif cont.dim() == 2:
        if code_idx < 0 or code_idx >= cont.size(1):
            raise IndexError(f"code_idx ({code_idx}) out of bounds for code tensor with {cont.size(1)} dimensions")
        c = cont[:, code_idx]
    else:
        raise ValueError(f"Expected 1D or 2D continuous code tensor, got shape {cont.shape}")


    c_norm = torch.clamp(c, -1.0, 1.0)
    p_target = p_min + (c_norm + 1.0) * 0.5 * (p_max - p_min)
    return p_target


def porosity_alignment_loss(
    rho: torch.Tensor,
    cont: torch.Tensor,
    code_idx: int = 0,
    p_min: float = 0.40,
    p_max: float = 0.70,
    loss_type: Literal["mse", "l1", "smooth_l1"] = "mse",
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> Tuple[torch.Tensor, Dict[str, float]]:


    if rho.ndim not in (3, 4) or (rho.ndim == 4 and rho.size(1) != 1) or rho.numel() == 0:
        raise ValueError("rho must be nonempty (B,H,W) or (B,1,H,W)")
    if not torch.isfinite(rho).all() or (rho < 0).any() or (rho > 1).any():
        raise ValueError("rho must contain finite density values in [0,1]")
    actual_porosity = porosity_from_image(rho)
    target_porosity = porosity_target_from_code(cont, code_idx=code_idx, p_min=p_min, p_max=p_max)
    if actual_porosity.shape != target_porosity.shape:
        raise ValueError("Density and continuous codes must have the same batch size")
    target_porosity = target_porosity.to(device=actual_porosity.device, dtype=actual_porosity.dtype)


    diff = actual_porosity - target_porosity

    if loss_type == "mse":
        elementwise_loss = diff ** 2
    elif loss_type == "l1":
        elementwise_loss = torch.abs(diff)
    elif loss_type == "smooth_l1":
        elementwise_loss = F.smooth_l1_loss(actual_porosity, target_porosity, beta=0.01, reduction="none")
    else:
        raise ValueError(f"Unsupported loss_type: {loss_type}. Choose from 'mse', 'l1', 'smooth_l1'.")

    if reduction == "mean":
        loss = elementwise_loss.mean()
    elif reduction == "sum":
        loss = elementwise_loss.sum()
    elif reduction == "none":
        loss = elementwise_loss
    else:
        raise ValueError(f"Unsupported reduction: {reduction}. Choose from 'mean', 'sum', 'none'.")


    with torch.no_grad():
        mae = torch.abs(diff).mean().item()
        actual_mean = actual_porosity.mean().item()
        target_mean = target_porosity.mean().item()


        b_size = actual_porosity.size(0)
        if b_size > 1 and actual_porosity.std() > 1e-6 and target_porosity.std() > 1e-6:
            c_dev = target_porosity - target_porosity.mean()
            p_dev = actual_porosity - actual_porosity.mean()
            corr = (c_dev * p_dev).mean() / (c_dev.std(unbiased=False) * p_dev.std(unbiased=False) + 1e-8)
            corr_val = float(torch.clamp(corr, -1.0, 1.0).item())
        else:
            corr_val = 0.0

    metrics = {
        "loss_align_porosity": float(loss.item() if reduction != "none" else loss.mean().item()),
        "porosity_actual_mean": float(actual_mean),
        "porosity_target_mean": float(target_mean),
        "porosity_mae": float(mae),
        "porosity_batch_corr": float(corr_val),
    }

    return loss, metrics


def pairwise_ranking_alignment_loss(
    properties: torch.Tensor,
    cont: torch.Tensor,
    margin: float = 0.0,
    scale: float = 10.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:


    if properties.shape != cont.shape:
        raise ValueError(f"Shape mismatch between properties {properties.shape} and cont {cont.shape}")

    batch_size, n_dims = cont.shape
    if batch_size < 2:
        zero_loss = properties.new_tensor(0.0, requires_grad=True)
        return zero_loss, {"loss_pairwise_ranking": 0.0}

    terms = []
    correlations = []

    for j in range(n_dims):
        dc = cont[:, j, None] - cont[:, j][None, :]
        dp = properties[:, j, None] - properties[:, j][None, :]
        mask = dc.abs() > 0.05

        if mask.any():
            term = F.softplus(-(dc[mask] * dp[mask] - margin) * scale).mean()
        else:
            term = properties.new_tensor(0.0)
        terms.append(term)

        with torch.no_grad():
            cx = cont[:, j] - cont[:, j].mean()
            px = properties[:, j] - properties[:, j].mean()
            c_std = cx.square().mean().sqrt()
            p_std = px.square().mean().sqrt()
            if c_std > 1e-6 and p_std > 1e-6:
                corr = (cx * px).mean() / (c_std * p_std + 1e-8)
                correlations.append(float(corr.item()))
            else:
                correlations.append(0.0)

    total_loss = sum(terms) / max(1, len(terms))
    metrics = {
        "loss_pairwise_ranking": float(total_loss.item()),
        **{f"property_corr_dim{j}": corr for j, corr in enumerate(correlations)},
    }
    return total_loss, metrics

