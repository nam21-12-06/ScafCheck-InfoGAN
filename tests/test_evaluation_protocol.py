"""Tests evaluation protocol behavior."""

import numpy as np
import pytest
import torch

from src.evaluation.protocol import (
    bootstrap_mean_ci, make_latents, memorisation_summary, nearest_neighbour,
    per_sample_geometry, q_recovery, unique_topology_pixel_ratio,
)


def test_latents_are_deterministic_and_do_not_touch_global_rng():
    torch.manual_seed(0)
    np.random.seed(0)
    before = (torch.rand(1).item(), np.random.rand())
    torch.manual_seed(0)
    np.random.seed(0)
    a = make_latents(16, 64, 3, 3, seed=7)
    after = (torch.rand(1).item(), np.random.rand())
    b = make_latents(16, 64, 3, 3, seed=7)
    assert a.sha256 == b.sha256
    assert make_latents(16, 64, 3, 3, seed=8).sha256 != a.sha256
    assert before == after
    assert a.cont.min() >= -1 and a.cont.max() <= 1 and set(a.cat) <= {0, 1, 2}


def test_bootstrap_ci_brackets_mean_and_shrinks_with_n():
    rng = np.random.default_rng(0)
    small = bootstrap_mean_ci(rng.random(20) < 0.7, n_boot=1000)
    large = bootstrap_mean_ci(rng.random(2000) < 0.7, n_boot=1000)
    for ci in (small, large):
        assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert (large["ci_high"] - large["ci_low"]) < (small["ci_high"] - small["ci_low"])
    assert bootstrap_mean_ci([])["mean"] is None


def _bar(width=32, cut=False, h=128):
    rho = torch.zeros(1, 1, h, h)
    rho[..., :, h // 2 - width // 2:h // 2 + width // 2] = 1.0
    rho[..., h // 2 - 8:h // 2 + 8, :] = 1.0
    if cut:
        rho[..., h // 4:h // 4 + 2, :] = 0.0
    return rho


def test_geometry_spans_and_validity():
    good, cut = per_sample_geometry(torch.cat([_bar(), _bar(cut=True)]))
    assert good["solid_span_axis0"] == 1.0 and good["validity_strict"] == 1.0
    assert cut["solid_span_axis0"] == 0.0
    assert good["pore_span_axis1"] == 0.0, "the vertical bar blocks left-right pore flow"


def test_one_pixel_strut_fails_minimum_feature_but_morphology_passes():
    rho = torch.zeros(1, 1, 128, 128)
    rho[..., 20:108, 20:60] = 1.0
    rho[..., 60, 60:100] = 1.0
    rho[..., 40:80, 100:110] = 1.0
    rec = per_sample_geometry(rho)[0]
    assert rec["validity_morphology"] == 1.0
    assert rec["passes_strut_2px"] == 0.0 and rec["validity_strict"] == 0.0


def test_nearest_neighbour_detects_exact_copies():
    train = torch.cat([_bar(width=w) for w in (16, 32, 48)])
    copies = train[[2, 0]].clone()
    nn = nearest_neighbour(copies, train)
    assert list(nn["index"]) == [2, 0]
    assert np.allclose(nn["iou"], 1.0) and np.allclose(nn["mse"], 0.0)
    summary = memorisation_summary(nn)
    assert summary["fraction_iou_to_nearest_at_least_0.90"] == 1.0


def test_unique_topology_counts_duplicates_once():
    batch = torch.cat([_bar(), _bar(), _bar(width=48)])
    assert unique_topology_pixel_ratio(batch) == pytest.approx(2 / 3)


def test_q_recovery_perfect_and_random_codes():
    rng = np.random.default_rng(0)
    cat = rng.integers(0, 3, 512)
    cont = rng.uniform(-1, 1, (512, 3))
    perfect = q_recovery(cat, cat, cont, cont, repeat_migs=[0.5])
    noise = q_recovery(cat, rng.integers(0, 3, 512), cont, rng.uniform(-1, 1, (512, 3)))
    assert perfect["cat_recovery_accuracy"] == 1.0
    assert all(r == pytest.approx(1.0) for r in perfect["cont_recovery_r2"])
    assert perfect["q_mig"] > 0.5 > noise["q_mig"]
    assert perfect["q_mig_over_latent_tuples"]["n_tuples"] == 2
