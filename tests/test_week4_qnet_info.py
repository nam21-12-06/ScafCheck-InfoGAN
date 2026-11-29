"""Tests week4 qnet info behavior."""

import pytest
import torch

from src.losses.info_loss import info_cat_loss, info_cont_loss, info_loss
from src.models.q_network import QNetwork


def test_T01_qnetwork_4d_forward_shape():

    batch_size, in_features, h, w = 4, 256, 16, 16
    c_cat, c_cont = 3, 3

    q_net = QNetwork(in_features=in_features, c_cat=c_cat, c_cont=c_cont)
    feats = torch.randn(batch_size, in_features, h, w)

    cat_logits, cont_mu, cont_logvar = q_net(feats)

    assert cat_logits.shape == (batch_size, c_cat), f"Expected cat_logits shape {(batch_size, c_cat)}, got {cat_logits.shape}"
    assert cont_mu.shape == (batch_size, c_cont), f"Expected cont_mu shape {(batch_size, c_cont)}, got {cont_mu.shape}"
    assert cont_logvar.shape == (batch_size, c_cont), f"Expected cont_logvar shape {(batch_size, c_cont)}, got {cont_logvar.shape}"


def test_T02_qnetwork_2d_fallback_forward_shape():

    batch_size, in_features = 4, 256
    c_cat, c_cont = 3, 3

    q_net = QNetwork(in_features=in_features, c_cat=c_cat, c_cont=c_cont)
    feats = torch.randn(batch_size, in_features)

    cat_logits, cont_mu, cont_logvar = q_net(feats)

    assert cat_logits.shape == (batch_size, c_cat)
    assert cont_mu.shape == (batch_size, c_cont)
    assert cont_logvar.shape == (batch_size, c_cont)


def test_T03_qnetwork_cont_mu_tanh_bounded():

    q_net = QNetwork(in_features=256, c_cat=3, c_cont=3)
    feats = torch.randn(10, 256, 8, 8) * 100.0

    _, cont_mu, _ = q_net(feats)

    assert (cont_mu > -1.0).all() and (cont_mu < 1.0).all(), "cont_mu must be bounded within (-1, 1)"


def test_T04_info_cat_loss():

    batch_size, c_cat = 4, 3
    cat_logits = torch.randn(batch_size, c_cat)


    cat_target_1d = torch.tensor([0, 1, 2, 0])
    loss_1d = info_cat_loss(cat_logits, cat_target_1d)
    assert isinstance(loss_1d, torch.Tensor) and loss_1d.ndim == 0
    assert loss_1d.item() > 0.0


    cat_target_2d = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    loss_2d = info_cat_loss(cat_logits, cat_target_2d)
    assert loss_2d.item() > 0.0


def test_T05_info_cont_loss_fixed_and_nll_modes():

    batch_size, c_cont = 4, 3
    cont_mu = torch.randn(batch_size, c_cont)
    cont_targets = torch.randn(batch_size, c_cont)


    loss_fixed = info_cont_loss(cont_mu, cont_logvar=None, cont_target=cont_targets)
    expected_mse = 0.5 * ((cont_targets - cont_mu) ** 2).mean()
    assert torch.isclose(loss_fixed, expected_mse)


    cont_logvar = torch.zeros(batch_size, c_cont)
    loss_nll = info_cont_loss(cont_mu, cont_logvar=cont_logvar, cont_target=cont_targets)
    assert torch.isclose(loss_fixed, loss_nll)


    per_dim_none = info_cont_loss(cont_mu, cont_target=cont_targets, reduction="none")
    assert per_dim_none.shape == (batch_size, c_cont)

    with pytest.raises(ValueError, match="Unsupported reduction"):
        info_cont_loss(cont_mu, cont_target=cont_targets, reduction="invalid_mode")


def test_T06_info_loss_combined_and_logging():

    batch_size, c_cat, c_cont = 4, 3, 3
    cat_logits = torch.randn(batch_size, c_cat)
    cat_targets = torch.tensor([0, 1, 2, 0])
    cont_mu = torch.randn(batch_size, c_cont)
    cont_targets = torch.randn(batch_size, c_cont)

    total_loss, log_dict = info_loss(
        cat_logits=cat_logits,
        cat_targets_idx=cat_targets,
        cont_mu=cont_mu,
        cont_targets=cont_targets,
        w_cat=1.0,
        w_cont=1.0,
        beta=1.5,
    )

    assert isinstance(total_loss, torch.Tensor) and total_loss.ndim == 0
    assert total_loss.item() > 0.0


    assert "info_cat" in log_dict
    assert "info_cont" in log_dict
    assert "info_beta" in log_dict
    assert log_dict["info_beta"] == 1.5

    for j in range(c_cont):
        assert f"info_cont_dim_{j}" in log_dict
