"""Tests week3 pretrain behavior."""

import os
import sys
import tempfile
from pathlib import Path
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.data.topology_pretrain import TopologyPretrainDataset, build_pretrain_dataloader
from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.losses.gan_loss import hinge_d_loss, hinge_g_loss


def test_T01_synthetic_topology_dataset_shape_and_range():

    image_size = 128
    batch_size = 4
    n_samples = 10

    ds = TopologyPretrainDataset(n_samples=n_samples, image_size=image_size, seed=42)
    assert len(ds) == n_samples

    sample = ds[0]
    assert isinstance(sample, torch.Tensor)
    assert sample.shape == (1, image_size, image_size)
    assert sample.min().item() >= -1.0
    assert sample.max().item() <= 1.0

    loader = build_pretrain_dataloader(
        n_samples=n_samples,
        image_size=image_size,
        batch_size=batch_size,
        seed=42
    )
    batch = next(iter(loader))
    assert batch.shape == (batch_size, 1, image_size, image_size)
    assert batch.dtype == torch.float32


def test_T02_hinge_loss_functions():

    B = 4

    d_real = torch.randn(B, 1, 15, 15, requires_grad=True)
    d_fake = torch.randn(B, 1, 15, 15, requires_grad=True)

    loss_d = hinge_d_loss(d_real, d_fake)
    assert loss_d.dim() == 0
    assert loss_d.item() >= 0.0

    loss_g = hinge_g_loss(d_fake)
    assert loss_g.dim() == 0


    loss_d.backward()
    assert d_real.grad is not None
    assert d_fake.grad is not None


def test_T03_pretrain_training_step():

    device = torch.device("cpu")
    size = 128
    B = 2

    G = Generator(z_dim=32, c_cat=3, c_cont=3, image_size=size, base_ch=16).to(device)
    D = Discriminator(in_channels=1, base_ch=16, n_layers=3, use_spectral_norm=True).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=1e-3)
    opt_d = torch.optim.Adam(D.parameters(), lr=1e-3)

    real = torch.randn(B, 1, size, size, device=device)


    opt_d.zero_grad()
    z, _, cat_oh, cont = G.sample_codes(B, device)
    with torch.no_grad():
        fake = G(z, cat_oh, cont)

    d_real, _ = D(real)
    d_fake, _ = D(fake.detach())
    loss_d = hinge_d_loss(d_real, d_fake)
    loss_d.backward()
    opt_d.step()

    assert not torch.isnan(loss_d)


    opt_g.zero_grad()
    z, _, cat_oh, cont = G.sample_codes(B, device)
    fake = G(z, cat_oh, cont)

    d_fake, _ = D(fake)
    loss_g = hinge_g_loss(d_fake)
    loss_g.backward()
    opt_g.step()

    assert not torch.isnan(loss_g)


def test_T04_pretrain_checkpoint_save_load():

    G_src = Generator(z_dim=64, c_cat=3, c_cont=3, image_size=128, base_ch=16)
    G_dst = Generator(z_dim=64, c_cat=3, c_cont=3, image_size=128, base_ch=16)

    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "pretrain_generator.pt"
        torch.save(G_src.state_dict(), ckpt_path)

        assert ckpt_path.exists()

        state_dict = torch.load(ckpt_path, map_location="cpu")
        G_dst.load_state_dict(state_dict)


        for p1, p2 in zip(G_src.parameters(), G_dst.parameters()):
            assert torch.equal(p1, p2)


def test_T05_mode_collapse_guard_ssim():

    G = Generator(z_dim=64, c_cat=3, c_cont=3, image_size=128, base_ch=16)
    device = torch.device("cpu")
    z, _, cat_oh, cont = G.sample_codes(8, device)
    fake = G(z, cat_oh, cont)

    x = fake.detach().float().flatten(1)
    ssim_vals = []
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    for i in range(x.size(0)):
        for j in range(i + 1, x.size(0)):
            a, b = x[i], x[j]
            ma, mb = a.mean(), b.mean()
            va, vb = a.var(unbiased=False), b.var(unbiased=False)
            cov = ((a - ma) * (b - mb)).mean()
            ssim_vals.append(float((((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))).item()))
    intra_ssim = sum(ssim_vals) / len(ssim_vals) if ssim_vals else 1.0


    assert intra_ssim < 0.90

