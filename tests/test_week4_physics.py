"""Tests week4 physics behavior."""

import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.losses.physics import (
    connectivity_loss,
    directional_connectivity_loss,
    pore_loss,
    strut_loss,
    smoothness_loss,
    continuity_loss,
    binarization_loss,
    envelope_loss,
    spectral_loss,
    porosity_from_image,
    porosity_constraint_loss,
    PhysicsLossBundle,
)


def test_porosity_from_image_accuracy():

    B, H, W = 2, 32, 32


    solid = torch.ones(B, 1, H, W)
    p_solid = porosity_from_image(solid)
    assert p_solid.shape == (B,)
    assert torch.allclose(p_solid, torch.zeros(B), atol=1e-5)


    void = torch.zeros(B, 1, H, W)
    p_void = porosity_from_image(void)
    assert torch.allclose(p_void, torch.ones(B), atol=1e-5)


    half = torch.full((B, 1, H, W), 0.5)
    p_half = porosity_from_image(half)
    assert torch.allclose(p_half, torch.full((B,), 0.5), atol=1e-5)


def test_porosity_constraint_loss():

    target = 0.60
    eps = 0.03


    rho_valid = torch.full((2, 1, 32, 32), 1.0 - target)
    loss_valid = porosity_constraint_loss(rho_valid, target=target, eps=eps)
    assert loss_valid.item() == pytest.approx(0.0, abs=1e-5)


    rho_invalid = torch.full((2, 1, 32, 32), 1.0 - 0.85)
    loss_invalid = porosity_constraint_loss(rho_invalid, target=target, eps=eps)
    assert loss_invalid.item() > 0.15


def test_connectivity_loss_penalizes_isolated_islands():

    H, W = 32, 32

    connected = torch.zeros(1, 1, H, W)
    connected[0, 0, 14:18, :] = 1.0


    disconnected = torch.zeros(1, 1, H, W)
    disconnected[0, 0, 4:8, 4:8] = 1.0
    disconnected[0, 0, 24:28, 24:28] = 1.0

    loss_conn = connectivity_loss(connected, threshold=0.5, iters=20)
    loss_disconn = connectivity_loss(disconnected, threshold=0.5, iters=20)


    assert loss_conn.item() < 0.05
    assert loss_disconn.item() > loss_conn.item() + 0.3


def test_directional_connectivity_loss():

    H, W = 32, 32

    good_column = torch.zeros(1, 1, H, W)
    good_column[0, 0, :, 14:18] = 1.0


    broken_column = good_column.clone()
    broken_column[0, 0, 14:18, 14:18] = 0.0


    middle_blob = torch.zeros(1, 1, H, W)
    middle_blob[0, 0, 10:22, 10:22] = 1.0

    l_good = directional_connectivity_loss(good_column, phase="solid", axis=0, iters=25)
    l_broken = directional_connectivity_loss(broken_column, phase="solid", axis=0, iters=25)
    l_middle = directional_connectivity_loss(middle_blob, phase="solid", axis=0, iters=25)

    assert l_good.item() < l_broken.item()
    assert l_good.item() < l_middle.item()


def test_pore_loss_penalizes_trapped_cavities():

    H, W = 32, 32

    open_pore = torch.ones(1, 1, H, W)
    open_pore[0, 0, :, 14:18] = 0.0


    closed_pore = torch.ones(1, 1, H, W)
    closed_pore[0, 0, 12:20, 12:20] = 0.0

    l_open = pore_loss(open_pore, threshold=0.5, iters=20)
    l_closed = pore_loss(closed_pore, threshold=0.5, iters=20)


    assert l_open.item() < 0.05
    assert l_closed.item() > l_open.item() + 0.5


def test_strut_loss_penalizes_fragile_struts():

    H, W = 32, 32

    thick = torch.zeros(1, 1, H, W)
    thick[0, 0, 12:20, :] = 1.0


    thin = torch.zeros(1, 1, H, W)
    thin[0, 0, 16:17, :] = 1.0

    l_thick = strut_loss(thick, threshold=0.5, erode_iters=1)
    l_thin = strut_loss(thin, threshold=0.5, erode_iters=1)

    assert l_thick.item() < l_thin.item()


def test_binarization_loss():

    binary = torch.zeros(1, 1, 16, 16)
    binary[..., :8, :] = 1.0
    gray = torch.full((1, 1, 16, 16), 0.5)

    l_bin = binarization_loss(binary)
    l_gray = binarization_loss(gray)

    assert l_bin.item() == pytest.approx(0.0, abs=1e-5)
    assert l_gray.item() == pytest.approx(1.0, abs=1e-5)
    assert l_bin.item() < l_gray.item()


def test_continuity_closing_loss():

    bridge = torch.zeros(1, 1, 32, 32)
    bridge[..., :, 14:18] = 1.0
    broken = bridge.clone()
    broken[..., 15:17, 14:18] = 0.0

    assert continuity_loss(bridge) < continuity_loss(broken)


def test_smoothness_loss():

    smooth = torch.zeros(1, 1, 32, 32)
    smooth[..., 10:22, 10:22] = 1.0

    noisy = smooth + torch.randn_like(smooth) * 0.2
    noisy = noisy.clamp(0.0, 1.0)

    assert smoothness_loss(smooth) < smoothness_loss(noisy)


def test_all_physics_losses_are_differentiable():

    rho = torch.rand(2, 1, 32, 32, requires_grad=True)
    real_rho = torch.rand(2, 1, 32, 32)

    losses = [
        connectivity_loss(rho),
        directional_connectivity_loss(rho, phase="solid", axis=0, iters=10),
        pore_loss(rho),
        strut_loss(rho),
        smoothness_loss(rho),
        continuity_loss(rho),
        binarization_loss(rho),
        spectral_loss(rho, real_rho),
        porosity_constraint_loss(rho),
    ]

    total = sum(losses)
    assert torch.isfinite(total)
    total.backward()
    assert rho.grad is not None
    assert torch.isfinite(rho.grad).all()
    assert rho.grad.abs().sum() > 0


def test_physics_loss_bundle_curriculum():

    bundle = PhysicsLossBundle(
        w_conn=1.0,
        w_pore=1.0,
        w_strut=0.5,
        w_smooth=0.1,
        w_bin=0.2,
        curriculum_infogan_iters=5,
        warmup_iters=10,
    )

    rho = torch.full((1, 1, 32, 32), 0.5)


    total_step3, log3 = bundle(rho, step=3)
    assert log3["phys_ramp"] == 0.0
    assert "phys_conn" in log3
    assert "phys_pore" in log3


    total_step10, log10 = bundle(rho, step=10)
    assert 0.0 < log10["phys_ramp"] < 1.0
    assert total_step10.item() > 0.0


    total_step25, log25 = bundle(rho, step=25)
    assert log25["phys_ramp"] == 1.0

