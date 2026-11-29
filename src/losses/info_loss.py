"""Defines categorical and continuous InfoGAN recovery losses."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def info_cat_loss(cat_logits: torch.Tensor | None, cat_target: torch.Tensor | None) -> torch.Tensor:
    if cat_logits is None or cat_target is None:
        if cat_logits is not None:
            device = cat_logits.device
        elif cat_target is not None:
            device = cat_target.device
        else:
            device = "cpu"
        return torch.zeros((), device=device)

    if cat_target.dim() > 1 and cat_target.size(1) > 1:
        cat_target = cat_target.argmax(dim=1)
    return F.cross_entropy(cat_logits, cat_target.long())


def info_cont_loss(
    cont_mu: torch.Tensor | None,
    cont_logvar: torch.Tensor | None = None,
    cont_target: torch.Tensor | None = None,
    reduction: str = "mean",
) -> torch.Tensor:
    if cont_mu is None or cont_target is None:
        if cont_mu is not None:
            device = cont_mu.device
        elif cont_target is not None:
            device = cont_target.device
        else:
            device = "cpu"
        return torch.zeros((), device=device)

    diff_sq = (cont_target - cont_mu) ** 2
    if cont_logvar is not None:
        inv_var = torch.exp(-cont_logvar)
        per_dim = 0.5 * (cont_logvar + diff_sq * inv_var)
    else:
        per_dim = 0.5 * diff_sq

    if reduction == "none":
        return per_dim
    elif reduction == "mean":
        return per_dim.mean()
    elif reduction == "sum":
        return per_dim.sum()
    else:
        raise ValueError(
            f"Unsupported reduction: {reduction}. Expected 'none', 'mean', or 'sum'."
        )


def info_loss(
    cat_logits: torch.Tensor | None,
    cat_targets_idx: torch.Tensor | None,
    cont_mu: torch.Tensor | None,
    cont_targets: torch.Tensor | None,
    cont_logvar: torch.Tensor | None = None,
    w_cat: float = 1.0,
    w_cont: float = 1.0,
    beta: float = 1.0,
    per_dim_weights: list[float] | None = None,
    cont_logvar_floor: float | None = None,
) -> Tuple[torch.Tensor, dict]:
    log = {}
    device = None
    parts = []

    if cat_logits is not None and cat_targets_idx is not None and cat_logits.size(1) > 0:
        cat_loss = info_cat_loss(cat_logits, cat_targets_idx)
        parts.append(beta * w_cat * cat_loss)
        log["info_cat"] = float(cat_loss.item())
        device = cat_logits.device
    else:
        log["info_cat"] = 0.0

    if cont_mu is not None and cont_targets is not None and cont_mu.size(1) > 0:
        if cont_logvar is not None and cont_logvar_floor is not None:
            cont_logvar = cont_logvar.clamp_min(cont_logvar_floor)
        per_dim = info_cont_loss(cont_mu, cont_logvar, cont_targets, reduction="none")

        if per_dim_weights is not None:
            weights = torch.as_tensor(list(per_dim_weights), dtype=per_dim.dtype, device=per_dim.device)
            if weights.numel() != per_dim.size(1):
                raise ValueError(
                    f"per_dim_weights must have length {per_dim.size(1)}, "
                    f"got {weights.numel()}"
                )
            weighted = per_dim * weights.unsqueeze(0)
            cont_loss = weighted.mean()
            for j, wj in enumerate(weights.tolist()):
                log[f"info_cont_dim_{j}_weight"] = float(wj)
        else:
            cont_loss = per_dim.mean()

        parts.append(beta * w_cont * cont_loss)
        log["info_cont"] = float(cont_loss.item())

        raw_sq = (cont_targets - cont_mu) ** 2
        for j in range(cont_mu.size(1)):
            log[f"info_cont_dim_{j}"] = float(raw_sq[:, j].mean().item())
        device = cont_mu.device
    else:
        log["info_cont"] = 0.0

    log["info_beta"] = float(beta)
    if not parts:
        total = torch.zeros((), device=device if device is not None else "cpu")
    else:
        total = sum(parts)

    return total, log
