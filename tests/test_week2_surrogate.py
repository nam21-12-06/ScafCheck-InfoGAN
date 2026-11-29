"""Tests week2 surrogate behavior."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.nn.functional as F

from src.models.surrogate import FEMSurrogate, proxy_targets

CSV_PATH = ROOT / "data" / "canonical_dataset" / "labels_kc.csv"
IMAGE_DIR = ROOT / "data" / "canonical_dataset" / "images"

pytestmark = pytest.mark.skipif(
    not CSV_PATH.exists() or not IMAGE_DIR.exists(),
    reason="Canonical dataset not found in data/canonical_dataset/.",
)


class TestFEMSurrogateModel:

    def test_T01_extract_features_shape(self):
        model = FEMSurrogate(in_channels=1, base_ch=16, n_factors=3)
        x = torch.randn(4, 1, 128, 128)
        feats = model.extract_features(x)
        assert feats.shape == (4, 64), f"Expected shape (4, 64), got {feats.shape}"

    def test_T02_forward_pass_shape(self):
        model = FEMSurrogate(in_channels=1, base_ch=16, n_factors=3)
        x = torch.randn(4, 1, 128, 128)
        factors = torch.randn(4, 3)
        out = model(x, factors)
        assert out.shape == (4, 2), f"Expected shape (4, 2), got {out.shape}"
        assert out.dtype == torch.float32

    def test_T03_proxy_targets(self):
        rho = torch.rand(4, 1, 128, 128)
        targets = proxy_targets(rho)
        assert targets.shape == (4, 2)
        assert (targets >= 0.0).all() and (targets <= 1.0).all()

    def test_T05_gradient_flow(self):
        model = FEMSurrogate(in_channels=1, base_ch=16, n_factors=3)
        x = torch.randn(2, 1, 128, 128)
        factors = torch.randn(2, 3)
        target = torch.tensor([[10.2, 0.5], [9.8, -0.2]])

        out = model(x, factors)
        loss = F.mse_loss(out, target)
        loss.backward()

        for name, param in model.named_parameters():
            assert param.grad is not None, f"Parameter {name} received no gradient"
            assert not torch.isnan(param.grad).any(), f"Gradient for {name} contains NaN"


class TestSurrogateTraining:

    def test_T04_zscore_loss_calculation(self):
        model = FEMSurrogate(in_channels=1, base_ch=16, n_factors=3)
        x = torch.randn(4, 1, 128, 128)
        factors = torch.randn(4, 3)
        comp_target = torch.tensor([10.1, 10.5, 9.8, 11.2])
        perm_target_z = torch.tensor([0.2, -1.1, 0.5, 1.3])

        preds = model(x, factors)
        loss_comp = F.mse_loss(preds[:, 0], comp_target)
        loss_perm = F.mse_loss(preds[:, 1], perm_target_z)
        total_loss = loss_comp + loss_perm

        assert not torch.isnan(total_loss), "Loss contains NaN"
        assert not torch.isinf(total_loss), "Loss contains Inf"
        assert total_loss.item() > 0.0

    def test_T06_short_training_run(self, tmp_path):
        from scripts.train_surrogate import train

        checkpoint_path = tmp_path / "test_surrogate.pth"
        train(
            csv_path=str(CSV_PATH),
            image_dir=str(IMAGE_DIR),
            checkpoint_path=str(checkpoint_path),
            epochs=1,
            batch_size=16,
        )

        assert checkpoint_path.exists(), "Checkpoint file was not created"
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        assert "model_state_dict" in ckpt
        assert "r2_comp" in ckpt
        assert ckpt["n_factors"] == 3
