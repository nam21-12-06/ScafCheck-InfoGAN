"""Tests week3 generator behavior."""

import os
import pytest
import torch
import torch.nn as nn
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.generator import Generator, _norm


def test_T01_group_norm_fallback():

    gn = _norm(out_ch=12, num_groups=8)

    assert isinstance(gn, nn.GroupNorm)
    assert gn.num_groups in [1, 2, 3, 4, 6, 12]
    assert 12 % gn.num_groups == 0


def test_T02_generator_forward_shape():

    netG = Generator(
        z_dim=64,
        c_cat=3,
        c_cont=3,
        image_size=256,
        base_ch=32,
    )
    B = 4
    z = torch.randn(B, 64)
    c_cat_oh = torch.zeros(B, 3)
    c_cat_oh[:, 0] = 1.0
    c_cont = torch.rand(B, 3) * 2 - 1

    out = netG(z, c_cat_oh, c_cont)


    assert out.shape == (B, 1, 256, 256)


    assert out.min().item() >= -1.0
    assert out.max().item() <= 1.0


def test_T03_sample_codes():

    netG = Generator(z_dim=64, c_cat=3, c_cont=3)
    device = torch.device('cpu')
    z, cat_idx, c_cat_oh, c_cont = netG.sample_codes(batch_size=5, device=device)

    assert z.shape == (5, 64)
    assert cat_idx.shape == (5,)
    assert c_cat_oh.shape == (5, 3)
    assert c_cont.shape == (5, 3)


    assert c_cont.min().item() >= -1.0
    assert c_cont.max().item() <= 1.0


    assert torch.all(c_cat_oh.sum(dim=1) == 1.0)


def test_T04_gradient_flow():

    netG = Generator(base_ch=16)
    B = 2
    z = torch.randn(B, 64, requires_grad=True)
    c_cat_oh = torch.zeros(B, 3, requires_grad=True)
    c_cont = torch.randn(B, 3, requires_grad=True)

    out = netG(z, c_cat_oh, c_cont)
    loss = out.mean()
    loss.backward()


    assert z.grad is not None
    assert c_cat_oh.grad is not None
    assert c_cont.grad is not None
