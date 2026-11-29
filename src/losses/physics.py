"""Defines differentiable scaffold geometry penalties."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _soft_mask(
    rho: torch.Tensor,
    threshold: float = 0.5,
    sharpness: float = 25.0,
) -> torch.Tensor:

    return torch.sigmoid(sharpness * (rho - threshold))


def _avg_pool_same(x: torch.Tensor, kernel: int = 5) -> torch.Tensor:

    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    return F.avg_pool2d(x, kernel_size=kernel, stride=1, padding=pad)


def _boundary_mask(shape: Tuple[int, ...], device: torch.device) -> torch.Tensor:


    B, C, H, W = shape
    m = torch.zeros((1, 1, H, W), device=device)
    m[..., 0, :] = 1.0
    m[..., -1, :] = 1.0
    m[..., :, 0] = 1.0
    m[..., :, -1] = 1.0
    return m


def _soft_largest_component(
    phase: torch.Tensor,
    seed: torch.Tensor,
    iters: int = 32,
    kernel: int = 3,
) -> torch.Tensor:


    if kernel < 3:
        kernel = 3
    if kernel % 2 == 0:
        kernel += 1
    pad = kernel // 2
    reach = (seed * phase).clamp(0.0, 1.0)
    for _ in range(int(iters)):
        dilated = F.max_pool2d(reach, kernel_size=kernel, stride=1, padding=pad)
        reach = torch.minimum(dilated, phase)
    return reach


CONNECTIVITY_MODES = ("legacy", "strict")
STRICT_WORK_RESOLUTION = 128


def _check_mode(mode: str) -> None:
    if mode not in CONNECTIVITY_MODES:
        raise ValueError(f"connectivity mode must be one of {CONNECTIVITY_MODES}, got {mode!r}")


def _conservative_downsample(phase: torch.Tensor, work_resolution: int = STRICT_WORK_RESOLUTION) -> torch.Tensor:

    factor = max(1, int(phase.size(-1)) // int(work_resolution))
    if factor == 1:
        return phase
    return -F.max_pool2d(-phase, kernel_size=factor, stride=factor)


def _soft_reach_until_converged(
    phase: torch.Tensor,
    seed: torch.Tensor,
    max_iters: Optional[int] = None,
    check_every: int = 8,
    tol: float = 1e-4,
) -> torch.Tensor:


    h, w = phase.shape[-2:]
    limit = int(max_iters) if max_iters is not None else 2 * (h + w)
    reach = (seed * phase).clamp(0.0, 1.0)
    previous = reach.detach()
    for step in range(1, limit + 1):
        reach = torch.minimum(F.max_pool2d(reach, kernel_size=3, stride=1, padding=1), phase)
        if step % check_every == 0:
            current = reach.detach()
            if float((current - previous).abs().max()) < tol:
                break
            previous = current
    return reach


def _largest_component_seed(phase: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:


    from scipy import ndimage

    binary = (phase.detach() > threshold).cpu().numpy()
    seed = np.zeros(binary.shape, dtype=np.float32)
    structure = np.ones((3, 3), dtype=bool)
    flat_argmax = phase.detach().flatten(1).argmax(dim=1).cpu().numpy()
    for b in range(binary.shape[0]):
        labels, n = ndimage.label(binary[b, 0], structure=structure)
        if n == 0:
            seed[b, 0].flat[int(flat_argmax[b])] = 1.0
            continue
        sizes = np.bincount(labels.ravel())[1:]
        seed[b, 0] = (labels == (int(np.argmax(sizes)) + 1)).astype(np.float32)
    return torch.from_numpy(seed).to(device=phase.device, dtype=phase.dtype)


def binarity_loss(rho: torch.Tensor) -> torch.Tensor:

    return (rho * (1.0 - rho)).mean()


def fragment_count_loss(rho: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:


    from scipy import ndimage

    binary = (rho.detach() > threshold).cpu().numpy()
    values = []
    for b in range(rho.size(0)):
        labels, n = ndimage.label(binary[b, 0], structure=np.ones((3, 3), dtype=bool))
        if n <= 1:
            values.append(rho[b].sum() * 0.0)
            continue
        sizes = np.bincount(labels.ravel())[1:]
        largest = int(np.argmax(sizes)) + 1
        label_map = torch.from_numpy(labels.astype(np.int64, copy=False)).to(device=rho.device).flatten()
        sums = torch.zeros(n + 1, device=rho.device, dtype=rho.dtype).scatter_add(0, label_map, rho[b, 0].flatten())
        counts = torch.bincount(label_map, minlength=n + 1).clamp_min(1).to(dtype=rho.dtype)
        means = sums / counts
        keep = torch.ones(n + 1, device=rho.device, dtype=torch.bool)
        keep[0] = False
        keep[largest] = False
        values.append(torch.log1p(means[keep].sum()))
    return torch.stack(values).mean()


def connectivity_loss(
    rho: torch.Tensor,
    threshold: float = 0.5,
    iters: int = 32,
    kernel: int = 5,
    sharpness: float = 25.0,
    mode: str = "legacy",
) -> torch.Tensor:


    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")
    _check_mode(mode)

    if mode == "strict":
        solid = _conservative_downsample(_soft_mask(rho, threshold=threshold, sharpness=sharpness))
        seed = _largest_component_seed(solid)
        reach = _soft_reach_until_converged(solid, seed)
        disconnected_frac = 1.0 - reach.sum(dim=[1, 2, 3]) / (solid.sum(dim=[1, 2, 3]) + 1e-6)
        return disconnected_frac.clamp_min(0.0).mean()

    if rho.size(-1) > 64:
        factor = rho.size(-1) // 64
        rho_sub = F.avg_pool2d(rho, kernel_size=factor, stride=factor)
    else:
        rho_sub = rho

    solid = _soft_mask(rho_sub, threshold=threshold, sharpness=sharpness)


    flat = solid.flatten(2)
    argmax = flat.argmax(dim=2)
    seed = torch.zeros_like(flat)
    seed.scatter_(2, argmax.unsqueeze(2), 1.0)
    seed = seed.view_as(solid)

    reach = _soft_largest_component(solid, seed, iters=iters, kernel=kernel)
    total_mass = solid.sum(dim=[1, 2, 3]) + 1e-6
    reach_mass = reach.sum(dim=[1, 2, 3])
    disconnected_frac = 1.0 - reach_mass / total_mass
    return disconnected_frac.clamp_min(0.0).mean()


def directional_connectivity_loss(
    rho: torch.Tensor,
    *,
    phase: str = "solid",
    axis: int = 0,
    threshold: float = 0.5,
    sharpness: float = 25.0,
    anchor_frac: float = 0.25,
    iters: int = 64,
    kernel: int = 5,
    unreachable_weight: float = 0.25,
    reduction: str = "mean",
    mode: str = "legacy",
) -> torch.Tensor:


    if phase not in {"solid", "pore"} or axis not in {0, 1}:
        raise ValueError("phase must be solid/pore and axis must be 0/1")
    _check_mode(mode)
    field = rho if phase == "solid" else 1.0 - rho
    soft = _soft_mask(field, threshold=threshold, sharpness=sharpness)
    if mode == "strict":
        soft = _conservative_downsample(soft)
    h, w = soft.shape[-2:]
    band = max(1, round((h if axis == 0 else w) * float(anchor_frac)))
    source = torch.zeros_like(soft)
    target = torch.zeros_like(soft)
    if axis == 0:
        source[..., :band, :] = 1.0
        target[..., -band:, :] = 1.0
    else:
        source[..., :, :band] = 1.0
        target[..., :, -band:] = 1.0

    if mode == "strict":
        reach = _soft_reach_until_converged(soft, source)
    else:
        reach = _soft_largest_component(soft, source, iters=iters, kernel=kernel)
    source_presence = (soft * source).flatten(1).amax(1)
    target_mass = (soft * target).sum((1, 2, 3)) + 1e-6
    reached_target = (reach * target).sum((1, 2, 3)) / target_mass
    unreachable = 1.0 - reach.sum((1, 2, 3)) / (soft.sum((1, 2, 3)) + 1e-6)
    loss = (1.0 - source_presence) + (1.0 - reached_target) + unreachable_weight * unreachable
    loss = loss.clamp_min(0.0)
    if reduction == "none":
        return loss
    if reduction != "mean":
        raise ValueError("reduction must be 'mean' or 'none'")
    return loss.mean()


def pore_loss(
    rho: torch.Tensor,
    threshold: float = 0.5,
    iters: int = 32,
    kernel: int = 5,
    sharpness: float = 25.0,
    mode: str = "legacy",
) -> torch.Tensor:


    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")
    _check_mode(mode)

    if mode == "strict":
        void = _conservative_downsample(_soft_mask(1.0 - rho, threshold=1.0 - threshold, sharpness=sharpness))
        seed = _boundary_mask(void.shape, void.device).expand_as(void).clone()
        reach = _soft_reach_until_converged(void, seed)
        isolated_frac = 1.0 - reach.sum(dim=[1, 2, 3]) / (void.sum(dim=[1, 2, 3]) + 1e-6)
        return isolated_frac.clamp_min(0.0).mean()

    if rho.size(-1) > 64:
        factor = rho.size(-1) // 64
        rho_sub = F.avg_pool2d(rho, kernel_size=factor, stride=factor)
    else:
        rho_sub = rho

    void = _soft_mask(1.0 - rho_sub, threshold=1.0 - threshold, sharpness=sharpness)
    seed = _boundary_mask(rho_sub.shape, rho_sub.device).expand_as(rho_sub).clone()
    reach = _soft_largest_component(void, seed, iters=iters, kernel=kernel)
    total_mass = void.sum(dim=[1, 2, 3]) + 1e-6
    reach_mass = reach.sum(dim=[1, 2, 3])
    isolated_frac = 1.0 - reach_mass / total_mass
    return isolated_frac.clamp_min(0.0).mean()


def strut_loss(
    rho: torch.Tensor,
    threshold: float = 0.5,
    erode_iters: int = 2,
    sharpness: float = 25.0,
) -> torch.Tensor:


    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")
    solid = _soft_mask(rho, threshold=threshold, sharpness=sharpness)
    eroded = solid
    for _ in range(int(erode_iters)):
        eroded = -F.max_pool2d(-eroded, kernel_size=3, stride=1, padding=1)
    fragile = (solid - eroded).clamp_min(0.0)
    total_mass = solid.sum(dim=[1, 2, 3]) + 1e-6
    fragile_frac = fragile.sum(dim=[1, 2, 3]) / total_mass
    return fragile_frac.clamp_min(0.0).mean()


def smoothness_loss(
    rho: torch.Tensor,
    target: str = "void",
    threshold: float = 0.5,
    sharpness: float = 25.0,
) -> torch.Tensor:


    if rho.dim() != 4 or rho.size(1) != 1:
        raise ValueError("rho must be (B, 1, H, W)")
    if target == "void":
        phase = _soft_mask(1.0 - rho, threshold=1.0 - threshold, sharpness=sharpness)
    elif target == "solid":
        phase = _soft_mask(rho, threshold=threshold, sharpness=sharpness)
    else:
        raise ValueError(f"Unknown target: {target}")

    lap_kernel = torch.tensor(
        [[0.0,  1.0, 0.0],
         [1.0, -4.0, 1.0],
         [0.0,  1.0, 0.0]],
        device=rho.device, dtype=rho.dtype,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(phase, lap_kernel, padding=1)
    return lap.abs().mean()


def envelope_loss(
    rho: torch.Tensor,
    background_mask: Optional[torch.Tensor] = None,
    solid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    terms = []
    if background_mask is not None:
        bg = background_mask.to(device=rho.device, dtype=rho.dtype)
        terms.append((rho * bg).mean())
    if solid_mask is not None:
        solid = solid_mask.to(device=rho.device, dtype=rho.dtype)
        terms.append(((1.0 - rho) * solid).mean())
    return sum(terms, rho.new_tensor(0.0))


def spectral_loss(rho_fake: torch.Tensor, rho_real: torch.Tensor) -> torch.Tensor:

    if rho_fake.shape[-2:] != rho_real.shape[-2:]:
        rho_real = F.interpolate(rho_real, rho_fake.shape[-2:], mode="bilinear", align_corners=False)
    def feature(x: torch.Tensor) -> torch.Tensor:
        x = x - x.mean(dim=(-2, -1), keepdim=True)
        spec = torch.fft.rfft2(x, norm="ortho").abs().square()
        feat = torch.log1p(spec)
        return feat / (feat.square().mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-6)
    fake_feat = feature(rho_fake)
    real_target = feature(rho_real).mean(dim=0, keepdim=True)
    return F.mse_loss(fake_feat, real_target.expand_as(fake_feat))


def continuity_loss(rho: torch.Tensor) -> torch.Tensor:

    solid = _soft_mask(rho)
    dilated = F.max_pool2d(solid, 3, stride=1, padding=1)
    closed = -F.max_pool2d(-dilated, 3, stride=1, padding=1)
    return (closed - solid).clamp_min(0.0).mean()


def binarization_loss(rho: torch.Tensor) -> torch.Tensor:

    return (4.0 * rho * (1.0 - rho)).mean()


def porosity_from_image(rho: torch.Tensor) -> torch.Tensor:


    if rho.dim() == 4:
        return 1.0 - rho.mean(dim=[-3, -2, -1])
    elif rho.dim() == 3:
        return 1.0 - rho.mean(dim=[-2, -1])
    return 1.0 - rho.mean()


def porosity_constraint_loss(
    rho: torch.Tensor,
    target: float = 0.60,
    eps: float = 0.03,
) -> torch.Tensor:

    porosity = porosity_from_image(rho)
    violation = torch.clamp(torch.abs(porosity - target) - eps, min=0.0)
    return violation.mean()


def hard_envelope_mask(
    rho: torch.Tensor,
    background_mask: Optional[torch.Tensor] = None,
    solid_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:

    out = rho.clone()
    if background_mask is not None:
        out = out * (1.0 - background_mask.to(out.device, out.dtype))
    if solid_mask is not None:
        s = solid_mask.to(out.device, out.dtype)
        out = out * (1.0 - s) + s
    return out.clamp(0.0, 1.0)


@dataclass
class PhysicsLossBundle:


    w_conn: float = 1.0
    w_pore: float = 1.0
    w_directional_conn: float = 0.0
    w_directional_pore: float = 0.0
    w_strut: float = 0.5
    w_smooth: float = 0.1
    w_envelope: float = 0.0
    w_spectrum: float = 0.0
    w_continuity: float = 0.0
    w_bin: float = 0.0
    w_bin_start: float = 0.0
    bin_warmup_start_frac: float = 0.7
    bin_start_frac: Optional[float] = None
    bin_full_frac: Optional[float] = None
    total_iters: int = 0
    background_mask: Optional[torch.Tensor] = None
    solid_mask: Optional[torch.Tensor] = None
    warmup_iters: int = 0
    curriculum_infogan_iters: int = 0
    threshold: float = 0.5
    conn_iters: int = 32
    conn_kernel: int = 5
    strut_erode_iters: int = 2
    smooth_target: str = "void"

    def _ramp(self, step: int) -> float:

        cur = max(0, int(self.curriculum_infogan_iters))
        if step <= cur:
            return 0.0
        if self.warmup_iters <= 0:
            return 1.0
        rel = step - cur
        return float(min(1.0, rel / max(1, self.warmup_iters)))

    def __call__(
        self,
        rho: torch.Tensor,
        step: int = 0,
        real_rho: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:

        ramp = self._ramp(step)

        l_conn = connectivity_loss(rho, self.threshold, self.conn_iters, self.conn_kernel)
        l_pore = pore_loss(rho, self.threshold, self.conn_iters, self.conn_kernel)
        l_dir_conn = directional_connectivity_loss(
            rho, phase="solid", axis=0, threshold=self.threshold,
            iters=self.conn_iters, kernel=self.conn_kernel,
        )
        l_dir_pore = directional_connectivity_loss(
            rho, phase="pore", axis=1, threshold=self.threshold,
            iters=self.conn_iters, kernel=self.conn_kernel,
        )
        l_strut = strut_loss(rho, self.threshold, self.strut_erode_iters)
        l_smooth = smoothness_loss(rho, self.smooth_target, self.threshold)
        l_envelope = envelope_loss(rho, self.background_mask, self.solid_mask)
        l_spectrum = spectral_loss(rho, real_rho) if real_rho is not None else rho.new_tensor(0.0)
        l_continuity = continuity_loss(rho)
        l_bin = binarization_loss(rho)

        if self.bin_start_frac is not None and self.total_iters > 0:
            frac = min(1.0, max(0.0, step / float(self.total_iters)))
            start = float(self.bin_start_frac)
            full = float(self.bin_full_frac if self.bin_full_frac is not None else start)
            bin_ramp = 0.0 if frac <= start else min(1.0, (frac - start) / max(1e-6, full - start))
        else:
            bin_start = float(self.bin_warmup_start_frac)
            bin_ramp = 0.0 if ramp <= bin_start else min(1.0, (ramp - bin_start) / max(1e-6, 1.0 - bin_start))

        total = ramp * (
            self.w_conn * l_conn
            + self.w_pore * l_pore
            + self.w_directional_conn * l_dir_conn
            + self.w_directional_pore * l_dir_pore
            + self.w_strut * l_strut
            + self.w_smooth * l_smooth
            + self.w_envelope * l_envelope
            + self.w_spectrum * l_spectrum
            + self.w_continuity * l_continuity
        )
        bin_weight = self.w_bin_start + bin_ramp * (self.w_bin - self.w_bin_start)
        total = total + bin_weight * l_bin

        return total, {
            "phys_conn": float(l_conn.item()),
            "phys_pore": float(l_pore.item()),
            "phys_directional_conn": float(l_dir_conn.item()),
            "phys_directional_pore": float(l_dir_pore.item()),
            "phys_strut": float(l_strut.item()),
            "phys_smooth": float(l_smooth.item()),
            "phys_envelope": float(l_envelope.item()),
            "phys_spectrum": float(l_spectrum.item()),
            "phys_continuity": float(l_continuity.item()),
            "phys_bin": float(l_bin.item()),
            "phys_bin_ramp": float(bin_ramp),
            "phys_bin_weight": float(bin_weight),
            "phys_ramp": float(ramp),
        }
