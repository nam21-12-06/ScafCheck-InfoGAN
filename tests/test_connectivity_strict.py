"""Tests connectivity strict behavior."""

import pytest
import torch

from src.losses.alignment import differentiable_geometry_properties
from src.losses.physics import connectivity_loss, directional_connectivity_loss, pore_loss

H = 256


def _two_blocks_with_gap(gap_px: int) -> torch.Tensor:

    rho = torch.zeros(1, 1, H, H)
    rho[..., 40:216, 20:140] = 1.0
    rho[..., 40:216, 140 + gap_px:200] = 1.0
    return rho


def _vertical_strut(gap_row: int | None = None, gap_px: int = 1) -> torch.Tensor:
    rho = torch.zeros(1, 1, H, H)
    rho[..., :, 112:144] = 1.0
    if gap_row is not None:
        rho[..., gap_row:gap_row + gap_px, :] = 0.0
    return rho


def _snake_path() -> torch.Tensor:

    rho = torch.zeros(1, 1, H, H)
    w = 16
    rho[..., 0:90, 16:16 + w] = 1.0
    rho[..., 74:90, 16:240] = 1.0
    rho[..., 74:180, 224:240] = 1.0
    rho[..., 164:180, 16:240] = 1.0
    rho[..., 164:H, 16:16 + w] = 1.0
    return rho


def test_strict_mode_detects_one_pixel_gap_that_legacy_bridges():
    rho = _two_blocks_with_gap(gap_px=1)
    right_fraction = (60 - 1) / (120 + 60 - 1)
    legacy = float(connectivity_loss(rho, mode="legacy"))
    strict = float(connectivity_loss(rho, mode="strict"))
    assert legacy < 0.05, "legacy path is expected to bridge a 1 px gap (documents the bug)"
    assert strict == pytest.approx(right_fraction, abs=0.03)


def test_strict_mode_reports_connected_scaffold_as_connected():
    rho = _two_blocks_with_gap(gap_px=0)
    assert float(connectivity_loss(rho, mode="strict")) < 1e-3


def test_strict_directional_detects_cut_strut():
    intact = float(directional_connectivity_loss(_vertical_strut(), mode="strict"))
    cut = float(directional_connectivity_loss(_vertical_strut(gap_row=128), mode="strict"))
    assert intact < 0.05
    assert cut > 0.9, "target band must be unreachable once the strut is cut"


def test_legacy_directional_jumps_one_pixel_cut_at_128():

    rho = torch.zeros(1, 1, 128, 128)
    rho[..., :, 48:80] = 1.0
    rho[..., 64:65, :] = 0.0
    assert float(directional_connectivity_loss(rho, mode="legacy")) < 0.05
    assert float(directional_connectivity_loss(rho, mode="strict")) > 0.9


def test_legacy_directional_cannot_reach_target_at_256_even_when_intact():


    intact = _vertical_strut()
    assert float(directional_connectivity_loss(intact, mode="legacy")) > 1.0
    assert float(directional_connectivity_loss(intact, mode="strict")) < 0.05


def test_strict_directional_follows_long_curved_path():
    snake = _snake_path()
    assert float(directional_connectivity_loss(snake, mode="strict")) < 0.1
    assert float(directional_connectivity_loss(snake, mode="legacy")) > 0.5, (
        "legacy reach budget (64 iterations x radius 2) cannot follow this path"
    )


def test_strict_pore_loss_detects_closed_pore_behind_thin_wall():
    rho = torch.zeros(1, 1, H, H)
    rho[..., 96:160, 96:160] = 1.0
    rho[..., 98:158, 98:158] = 0.0
    hole_fraction = (60 * 60) / float((1.0 - rho).sum())
    assert float(pore_loss(rho, mode="strict")) == pytest.approx(hole_fraction, rel=0.25)
    assert float(pore_loss(rho, mode="legacy")) < 0.5 * hole_fraction


def test_strict_losses_are_differentiable():
    rho = (_two_blocks_with_gap(gap_px=1) * 0.9 + 0.05).requires_grad_(True)
    loss = (connectivity_loss(rho, mode="strict") + pore_loss(rho, mode="strict")
            + directional_connectivity_loss(rho, mode="strict"))
    loss.backward()
    assert rho.grad is not None and torch.isfinite(rho.grad).all()
    assert rho.grad.abs().sum() > 0


def test_property_alignment_passes_mode_through():
    rho = torch.cat([_vertical_strut(), _vertical_strut(gap_row=128)])
    strict = differentiable_geometry_properties(rho, connectivity_mode="strict")[:, 2]
    legacy = differentiable_geometry_properties(rho, connectivity_mode="legacy")[:, 2]
    assert strict[0] > strict[1] + 0.9, "strict c3 proxy must rank intact above cut"
    assert abs(float(legacy[0] - legacy[1])) < 0.1, "legacy c3 proxy cannot tell them apart at 256^2"


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        connectivity_loss(torch.zeros(1, 1, 8, 8), mode="fast")
