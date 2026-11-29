"""Tests alignment loss behavior."""

import pytest
import torch

from src.losses.alignment import (
    differentiable_geometry_properties,
    property_alignment_loss,
    porosity_target_from_code,
    porosity_alignment_loss,
    pairwise_ranking_alignment_loss,
)
from src.models.generator import Generator


def test_geometry_proxy_semantics():
    thin = torch.zeros(1, 1, 32, 32)
    thin[:, :, :, 14:18] = 1
    thick = torch.zeros_like(thin)
    thick[:, :, :, 10:22] = 1
    props = differentiable_geometry_properties(torch.cat([thin, thick]))
    assert props[1, 0] > props[0, 0]
    pore_props = differentiable_geometry_properties(1 - torch.cat([thin, thick]))
    assert pore_props[1, 1] > pore_props[0, 1]
    broken = thin.clone()
    broken[:, :, 10:22, :] = 0
    connectivity = differentiable_geometry_properties(torch.cat([thin, broken]))[:, 2]
    assert connectivity[0] > connectivity[1]


def test_geometry_alignment_backpropagates_to_generator():
    generator = Generator(z_dim=8, c_cat=3, c_cont=3, image_size=32, base_ch=8)
    z, _, cat, cont = generator.sample_codes(4, torch.device("cpu"))
    rho = (generator(z, cat, cont) + 1) / 2
    loss, metrics = property_alignment_loss(rho, cont)
    loss.backward()
    assert torch.isfinite(loss)
    grads = [p.grad for p in generator.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum() for g in grads) > 0
    assert all(f"property_corr_dim{j}" in metrics for j in range(3))
    with pytest.raises(ValueError, match="B,3"):
        property_alignment_loss(rho.detach(), cont[:, :2])


def test_porosity_target_from_code_endpoints_and_midpoint():
    cont = torch.tensor([[-1.0, 0.0, 0.0],
                         [0.0, 0.0, 0.0],
                         [1.0, 0.0, 0.0]], dtype=torch.float32)

    p_targets = porosity_target_from_code(cont, code_idx=0, p_min=0.40, p_max=0.70)
    assert p_targets.shape == (3,)
    assert p_targets[0].item() == pytest.approx(0.40, abs=1e-5)
    assert p_targets[1].item() == pytest.approx(0.55, abs=1e-5)
    assert p_targets[2].item() == pytest.approx(0.70, abs=1e-5)


def test_porosity_target_clamping_and_1d_input():
    cont_1d = torch.tensor([-2.0, 0.5, 2.0], dtype=torch.float32)
    p_targets = porosity_target_from_code(cont_1d, p_min=0.40, p_max=0.70)
    assert p_targets[0].item() == pytest.approx(0.40, abs=1e-5)
    assert p_targets[1].item() == pytest.approx(0.55 + 0.15 * 0.5, abs=1e-5)
    assert p_targets[2].item() == pytest.approx(0.70, abs=1e-5)


def test_porosity_target_invalid_inputs():
    cont = torch.zeros(4, 3)
    with pytest.raises(ValueError, match="strictly less than"):
        porosity_target_from_code(cont, p_min=0.70, p_max=0.40)

    with pytest.raises(IndexError, match="out of bounds"):
        porosity_target_from_code(cont, code_idx=5)


def test_porosity_alignment_loss_zero_at_perfect_match():

    b_size = 4
    cont = torch.zeros(b_size, 3)
    rho = torch.full((b_size, 1, 32, 32), 0.45, dtype=torch.float32)

    loss, metrics = porosity_alignment_loss(rho, cont, code_idx=0, p_min=0.40, p_max=0.70)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)
    assert metrics["porosity_mae"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["porosity_actual_mean"] == pytest.approx(0.55, abs=1e-5)
    assert metrics["porosity_target_mean"] == pytest.approx(0.55, abs=1e-5)


def test_porosity_alignment_loss_gradient_flow_to_generator():
    G = Generator(z_dim=16, c_cat=3, c_cont=3, image_size=32, base_ch=16)
    z, _, cat_oh, cont = G.sample_codes(4, torch.device("cpu"))
    fake_imgs = G(z, cat_oh, cont)
    rho = (fake_imgs + 1.0) / 2.0

    loss, metrics = porosity_alignment_loss(rho, cont, code_idx=0, p_min=0.40, p_max=0.70)
    assert loss.requires_grad
    loss.backward()


    has_grad = False
    for p in G.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
            if p.grad.abs().sum() > 0:
                has_grad = True
    assert has_grad, "Generator parameters did not receive gradients from porosity_alignment_loss!"


def test_porosity_alignment_loss_types_and_reductions():
    cont = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    rho = torch.full((2, 1, 16, 16), 0.50)


    loss_mse, _ = porosity_alignment_loss(rho, cont, loss_type="mse", reduction="mean")
    expected_mse = 0.5 * (0.05**2 + 0.20**2)
    assert loss_mse.item() == pytest.approx(expected_mse, abs=1e-5)


    loss_l1, _ = porosity_alignment_loss(rho, cont, loss_type="l1", reduction="mean")
    expected_l1 = 0.5 * (0.05 + 0.20)
    assert loss_l1.item() == pytest.approx(expected_l1, abs=1e-5)


    loss_none, _ = porosity_alignment_loss(rho, cont, loss_type="l1", reduction="none")
    assert loss_none.shape == (2,)


def test_pairwise_ranking_alignment_loss():

    cont = torch.tensor([[-1.0, 0.0], [0.0, 0.5], [1.0, 1.0]])

    props_concordant = torch.tensor([[0.2, 0.1], [0.5, 0.4], [0.8, 0.9]])
    loss_low, metrics_low = pairwise_ranking_alignment_loss(props_concordant, cont)


    props_discordant = torch.tensor([[0.8, 0.9], [0.5, 0.4], [0.2, 0.1]])
    loss_high, metrics_high = pairwise_ranking_alignment_loss(props_discordant, cont)

    assert loss_high.item() > loss_low.item()
    assert metrics_low["property_corr_dim0"] > 0.9
    assert metrics_high["property_corr_dim0"] < -0.9


@pytest.mark.parametrize("bounds", [(float("nan"), .7), (.4, float("inf")), (-.1, .7), (.4, 1.1)])
def test_invalid_porosity_bounds(bounds):
    with pytest.raises(ValueError):
        porosity_target_from_code(torch.zeros(2, 3), p_min=bounds[0], p_max=bounds[1])


def test_alignment_rejects_broadcast_batch_and_nonfinite_density():
    with pytest.raises(ValueError, match="batch size"):
        porosity_alignment_loss(torch.ones(2, 1, 8, 8), torch.zeros(1, 3))
    with pytest.raises(ValueError, match="finite"):
        porosity_alignment_loss(torch.full((2, 1, 8, 8), float("nan")), torch.zeros(2, 3))


def test_alignment_evaluation_target_tracking_and_cross_effects():
    from scripts.eval_gan import porosity_target_metrics, porosity_cross_effects
    class AlignedGenerator(torch.nn.Module):
        z_dim, c_cat, c_cont = 4, 3, 3
        def __init__(self):
            super().__init__()
            self.anchor = torch.nn.Parameter(torch.zeros(()))
        def forward(self, z, cat, cont):
            porosity = .55 + .15 * cont[:, 0]
            return (1 - 2 * porosity).view(-1, 1, 1, 1).expand(-1, 1, 8, 8)
    g = AlignedGenerator()
    codes = torch.tensor([[-1., 0, 0], [0., 0, 0], [1., 0, 0]])
    rho = (g(torch.zeros(3, 4), torch.eye(3), codes) + 1) / 2
    tracking = porosity_target_metrics(rho, codes, {})
    assert tracking["mae"] == pytest.approx(0, abs=1e-7)
    assert tracking["r2"] == pytest.approx(1)
    cross = porosity_cross_effects(g, {}, seed=42)
    for code in ("c2", "c3"):
        assert cross["off_target_sweeps"][code]["porosity_range_mean"] == pytest.approx(0)
