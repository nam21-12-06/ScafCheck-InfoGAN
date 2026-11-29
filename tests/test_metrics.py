"""Tests metrics behavior."""

import numpy as np
import pytest
import torch

from src.utils.metrics import (
    compute_mig,
    directional_percolation_rate,
    diversity_ratio,
    intra_batch_ssim,
    manufacturing_validity_rate,
    physics_scorecard,
    sample_diversity,
    validity_rate,
)


def test_validity_rate_solid_block():


    rho = torch.zeros(2, 1, 64, 64)
    rho[:, :, 16:48, 16:48] = 1.0

    rate, details = validity_rate(rho, threshold=0.5, largest_cc_frac_min=0.75, min_strut_px=2)
    assert rate == 1.0
    assert all(details["is_valid"])
    assert all(f >= 0.75 for f in details["largest_cc"])


def test_validity_rate_disconnected_debris():

    rho = torch.zeros(2, 1, 64, 64)

    rho[:, :, 10, 10] = 1.0
    rho[:, :, 20, 20] = 1.0
    rho[:, :, 30, 30] = 1.0
    rho[:, :, 40, 40] = 1.0

    rate, details = validity_rate(rho, threshold=0.5, min_strut_px=2)
    assert rate == 0.0
    assert not any(details["is_valid"])


def test_directional_percolation_spanning():

    rho = torch.zeros(2, 1, 64, 64)

    rho[0, :, :, 28:36] = 1.0

    rho[1, :, :, :] = 1.0
    rho[1, :, 28:36, :] = 0.0

    rate, details = directional_percolation_rate(rho, threshold=0.5, solid_axis=0, pore_axis=1, anchor_frac=0.25)
    assert details["solid_percolation"][0] is True
    assert details["pore_percolation"][1] is True


def test_compute_mig_perfect_recovery():

    N = 100

    rng = np.random.default_rng(42)
    f1 = rng.uniform(-1, 1, size=(N, 1))
    f2 = rng.uniform(-1, 1, size=(N, 1))
    factors = np.concatenate([f1, f2], axis=1)


    codes = factors.copy()

    mig, shuffled_mig, _ = compute_mig(codes, factors, n_bins=5, shuffle_seed=42)
    assert mig > 0.5
    assert mig > shuffled_mig


def test_diversity_ratio_identical_samples():

    real_rho = torch.randn(8, 1, 32, 32).abs().clamp(0, 1)
    fake_identical = torch.ones(8, 1, 32, 32) * 0.5

    ratio = diversity_ratio(real_rho, fake_identical)
    assert ratio < 0.1


def test_mig_uses_consistent_entropy_units():
    factors = np.tile(np.arange(10), 100).reshape(-1, 1)
    score, _, _ = compute_mig(factors, factors)
    assert score == pytest.approx(1.0)


def test_local_ssim_matches_constant_image_formula():
    images = torch.tensor([0.0, 0.2, 0.8, 1.0]).view(4, 1, 1, 1).expand(-1, 1, 8, 8)
    expected = np.mean([
        (2 * a * b + 0.01 ** 2) / (a * a + b * b + 0.01 ** 2)
        for i, a in enumerate([0.0, 0.2, 0.8, 1.0])
        for b in [0.0, 0.2, 0.8, 1.0][i + 1:]
    ])
    assert intra_batch_ssim(images, max_pairs=100) == pytest.approx(expected)
    assert intra_batch_ssim(images, max_pairs=3) == intra_batch_ssim(images, max_pairs=3)


def test_diversity_ratio_undefined_for_constant_reference():
    assert np.isnan(diversity_ratio(torch.zeros(3, 1, 8, 8), torch.ones(3, 1, 8, 8)))


def test_interior_block_does_not_span_true_edges():
    rho = torch.zeros(1, 1, 64, 64)
    rho[:, :, 15:49, 28:36] = 1
    _, details = directional_percolation_rate(rho, anchor_frac=0.0)
    assert details["solid_rate"] == 0


def test_directional_percolation_default_anchor_fraction():

    rho = torch.zeros(1, 1, 64, 64)
    rho[:, :, 10:55, 28:36] = 1.0
    _, details = directional_percolation_rate(rho)
    assert details["solid_rate"] == 1.0


def test_thick_block_does_not_hide_one_pixel_branch():
    rho = torch.zeros(1, 1, 64, 64)
    rho[:, :, 8:30, 8:30] = 1
    rho[:, :, 18, 30:60] = 1
    rate, _ = validity_rate(rho)
    assert rate == 1
    _, details = validity_rate(rho)
    assert details["solid_opening_removed_fraction"][0] > 0


def test_iou_groups_are_order_independent():
    from scripts.eval_gan import calculate_unique_topology_ratio
    images = torch.zeros(3, 1, 16, 16)
    images[:, :, 2:10, 2:10] = 1
    images[1, :, 10, 2:6] = 1
    images[2, :, 10, 2:10] = 1
    expected = calculate_unique_topology_ratio(images)
    assert expected == pytest.approx(100 / 3)
    assert calculate_unique_topology_ratio(images[[1, 2, 0]]) == expected


def test_local_ssim_identical_and_spatially_different():
    image = torch.zeros(1, 1, 32, 32)
    image[:, :, 8:24, 8:24] = 1
    assert intra_batch_ssim(image.repeat(2, 1, 1, 1)) == pytest.approx(1)
    assert intra_batch_ssim(torch.cat([image, 1 - image])) < 0.5


def test_local_ssim_against_independent_window_calculation():
    from numpy.lib.stride_tricks import sliding_window_view
    rng = np.random.default_rng(7)
    a, b = rng.random((2, 12, 12))
    wa = sliding_window_view(a, (7, 7)).reshape(6, 6, 49)
    wb = sliding_window_view(b, (7, 7)).reshape(6, 6, 49)
    ma, mb = wa.mean(-1), wb.mean(-1)
    va, vb = wa.var(-1, ddof=1), wb.var(-1, ddof=1)
    cov = ((wa - ma[..., None]) * (wb - mb[..., None])).sum(-1) / 48
    expected = (((2*ma*mb + .01**2)*(2*cov + .03**2)) /
                ((ma**2 + mb**2 + .01**2)*(va + vb + .03**2))).mean()
    assert intra_batch_ssim(torch.tensor(np.stack([a,b]))[:, None]) == pytest.approx(expected, abs=1e-12)


def test_local_ssim_pair_sampling_is_reproducible():
    images = torch.tensor(np.random.default_rng(11).random((6, 1, 12, 12)))
    assert intra_batch_ssim(images, max_pairs=4, seed=7) == intra_batch_ssim(images, max_pairs=4, seed=7)
