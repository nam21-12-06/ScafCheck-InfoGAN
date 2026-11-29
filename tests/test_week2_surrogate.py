"""Tests week2 surrogate behavior."""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.nn.functional as F
import numpy as np

from src.models.surrogate import FEMSurrogate, proxy_targets


CSV_PATH = ROOT / "data" / "labels_kc.csv"
IMAGE_DIR = ROOT / "data" / "scaffold_dataset"


pytestmark = pytest.mark.skipif(
    not CSV_PATH.exists() or not IMAGE_DIR.exists(),
    reason="Data chưa có sẵn trong data/.",
)


def print_header(test_id: str, title: str):

    print("\n" + "=" * 75)
    print(f"[{test_id}] {title}")
    print("=" * 75)


class TestFEMSurrogateModel:


    def test_T01_extract_features_shape(self):


        print_header(
            "T01",
            "Kiểm tra extract_features()"
        )


        print("[1] Khởi tạo FEMSurrogate...")
        model = FEMSurrogate(
            in_channels=1,
            base_ch=16,
            n_factors=3,
        )

        print(f"    in_channels = {model.in_channels}")
        print(f"    base_ch     = {model.base_ch}")
        print(f"    n_factors   = {model.n_factors}")
        print(f"    feat_dim    = {model.feat_dim}")


        print("\n[2] Tạo input giả...")
        x = torch.randn(4, 1, 128, 128)

        print(f"    Input shape = {tuple(x.shape)}")


        print("\n[3] Gọi model.extract_features(x)...")
        feats = model.extract_features(x)

        print(f"    Feature shape = {tuple(feats.shape)}")


        expected_shape = (4, 64)

        print(f"\n[4] Expected shape = {expected_shape}")
        print(f"    Actual shape   = {tuple(feats.shape)}")

        assert feats.shape == expected_shape, (
            f"Expected shape {expected_shape}, "
            f"got {feats.shape}"
        )

        print("\n✅ T01 PASS: extract_features() trả về đúng (B, 64).")


    def test_T02_forward_pass_shape(self):


        print_header(
            "T02",
            "Kiểm tra Forward Pass với Metadata Factors"
        )


        print("[1] Khởi tạo FEMSurrogate...")
        model = FEMSurrogate(
            in_channels=1,
            base_ch=16,
            n_factors=3,
        )


        print("\n[2] Tạo input image...")
        x = torch.randn(4, 1, 128, 128)

        print(f"    Image shape = {tuple(x.shape)}")

        print("\n[3] Tạo metadata factors...")
        factors = torch.randn(4, 3)

        print(f"    Factors shape = {tuple(factors.shape)}")
        print(f"    Factors sample[0] = {factors[0].tolist()}")


        print("\n[4] Chạy forward pass...")
        out = model(x, factors)

        print(f"    Output shape = {tuple(out.shape)}")
        print(f"    Output sample[0] = {out[0].detach().tolist()}")


        expected_shape = (4, 2)

        print(f"\n[5] Expected shape = {expected_shape}")
        print(f"    Actual shape   = {tuple(out.shape)}")
        print(f"    Output dtype   = {out.dtype}")

        assert out.shape == expected_shape, (
            f"Expected shape {expected_shape}, "
            f"got {out.shape}"
        )

        assert out.dtype == torch.float32

        print("\n✅ T02 PASS: Forward pass hoạt động đúng.")


    def test_T03_proxy_targets(self):


        print_header(
            "T03",
            "Kiểm tra proxy_targets()"
        )


        print("[1] Tạo density tensor rho...")

        rho = torch.rand(4, 1, 128, 128)

        print(f"    rho shape = {tuple(rho.shape)}")
        print(f"    rho min   = {rho.min().item():.6f}")
        print(f"    rho max   = {rho.max().item():.6f}")
        print(f"    rho mean  = {rho.mean().item():.6f}")


        print("\n[2] Gọi proxy_targets(rho)...")

        targets = proxy_targets(rho)

        print(f"    Targets shape = {tuple(targets.shape)}")
        print("\n    Targets:")
        print(targets)


        stiffness_proxy = targets[:, 0]
        permeability_proxy = targets[:, 1]

        print("\n[3] Kiểm tra hai proxy:")

        print(
            f"    Stiffness proxy     = "
            f"{stiffness_proxy.tolist()}"
        )

        print(
            f"    Permeability proxy = "
            f"{permeability_proxy.tolist()}"
        )


        assert targets.shape == (4, 2)

        assert (
            targets >= 0.0
        ).all() and (
            targets <= 1.0
        ).all()

        print("\n✅ T03 PASS: proxy_targets() hoạt động đúng.")


    def test_T05_gradient_flow(self):


        print_header(
            "T05",
            "Kiểm tra Gradient Flow"
        )


        print("[1] Khởi tạo FEMSurrogate...")

        model = FEMSurrogate(
            in_channels=1,
            base_ch=16,
            n_factors=3,
        )


        print("\n[2] Tạo dữ liệu giả...")

        x = torch.randn(2, 1, 128, 128)
        factors = torch.randn(2, 3)

        target = torch.tensor([
            [10.2, 0.5],
            [9.8, -0.2],
        ])

        print(f"    x shape       = {tuple(x.shape)}")
        print(f"    factors shape = {tuple(factors.shape)}")
        print(f"    target shape  = {tuple(target.shape)}")


        print("\n[3] Forward pass...")

        out = model(x, factors)

        print(f"    Output shape = {tuple(out.shape)}")
        print(f"    Output =\n{out.detach()}")


        print("\n[4] Tính MSE loss...")

        loss = F.mse_loss(out, target)

        print(f"    Loss = {loss.item():.8f}")


        print("\n[5] Chạy loss.backward()...")

        loss.backward()

        print("    Backward hoàn tất.")


        print("\n[6] Kiểm tra gradients...")

        num_params = 0
        num_valid_grads = 0

        for name, param in model.named_parameters():

            num_params += 1

            assert param.grad is not None, (
                f"Parameter {name} không nhận được gradient!"
            )

            assert not torch.isnan(param.grad).any(), (
                f"Gradient {name} chứa NaN!"
            )

            grad_norm = param.grad.norm().item()

            print(
                f"    {name:40s} "
                f"grad_norm = {grad_norm:.6e}"
            )

            num_valid_grads += 1

        print(
            f"\n    Tổng parameters tensors = {num_params}"
        )
        print(
            f"    Có gradient hợp lệ      = {num_valid_grads}"
        )

        print(
            "\n✅ T05 PASS: Gradient truyền được qua toàn bộ model."
        )


class TestSurrogateTraining:


    def test_T04_zscore_loss_calculation(self):


        print_header(
            "T04",
            "Kiểm tra Z-Score Target Transform / Loss"
        )


        print("[1] Khởi tạo FEMSurrogate...")

        model = FEMSurrogate(
            in_channels=1,
            base_ch=16,
            n_factors=3,
        )


        print("\n[2] Tạo dữ liệu giả...")

        x = torch.randn(4, 1, 128, 128)
        factors = torch.randn(4, 3)

        comp_target = torch.tensor([
            10.1,
            10.5,
            9.8,
            11.2,
        ])

        perm_target_z = torch.tensor([
            0.2,
            -1.1,
            0.5,
            1.3,
        ])

        print(f"    x shape = {tuple(x.shape)}")
        print(f"    factors shape = {tuple(factors.shape)}")

        print(
            f"    Compliance target = "
            f"{comp_target.tolist()}"
        )

        print(
            f"    Permeability Z-score target = "
            f"{perm_target_z.tolist()}"
        )


        print("\n[3] Forward pass...")

        preds = model(x, factors)

        print(f"    Prediction shape = {tuple(preds.shape)}")
        print(f"    Predictions =\n{preds.detach()}")


        print("\n[4] Tính loss cho từng target...")

        loss_comp = F.mse_loss(
            preds[:, 0],
            comp_target,
        )

        loss_perm = F.mse_loss(
            preds[:, 1],
            perm_target_z,
        )

        total_loss = loss_comp + loss_perm

        print(
            f"    Compliance loss     = "
            f"{loss_comp.item():.8f}"
        )

        print(
            f"    Permeability loss   = "
            f"{loss_perm.item():.8f}"
        )

        print(
            f"    Total loss          = "
            f"{total_loss.item():.8f}"
        )


        print("\n[5] Kiểm tra NaN / Inf...")

        print(
            f"    Is NaN? = "
            f"{torch.isnan(total_loss).item()}"
        )

        print(
            f"    Is Inf? = "
            f"{torch.isinf(total_loss).item()}"
        )

        assert not torch.isnan(total_loss), (
            "Loss chứa giá trị NaN!"
        )

        assert not torch.isinf(total_loss), (
            "Loss chứa giá trị Inf!"
        )

        assert total_loss.item() > 0.0

        print(
            "\n✅ T04 PASS: Loss không chứa NaN/Inf."
        )


    def test_T06_short_training_run(self):


        print_header(
            "T06",
            "Chạy Short Training Run thực tế"
        )


        print("[1] Import train_surrogate.train()...")

        from scripts.train_surrogate import train


        print("\n[2] Dataset configuration:")

        print(f"    CSV path   = {CSV_PATH}")
        print(f"    Image dir  = {IMAGE_DIR}")

        print(f"    CSV exists?       = {CSV_PATH.exists()}")
        print(f"    Image dir exists? = {IMAGE_DIR.exists()}")


        checkpoint_path = "checkpoints/test_surrogate.pth"

        print("\n[3] Training configuration:")

        print("    epochs     = 1")
        print("    batch_size = 16")
        print(f"    checkpoint = {checkpoint_path}")


        print("\n[4] Bắt đầu training...")
        print("    ----------------------------------------")

        try:

            train(
                csv_path=str(CSV_PATH),
                image_dir=str(IMAGE_DIR),
                checkpoint_path=checkpoint_path,
                epochs=1,
                batch_size=16,
            )

            print("    ----------------------------------------")
            print("    Training function đã chạy xong.")


            ckpt_path = Path(checkpoint_path)

            print("\n[5] Kiểm tra checkpoint...")

            print(
                f"    Checkpoint tồn tại? "
                f"{ckpt_path.exists()}"
            )

            assert ckpt_path.exists(), (
                "Checkpoint file không được tạo!"
            )


            print("\n[6] Load checkpoint...")

            ckpt = torch.load(
                ckpt_path,
                map_location="cpu",
            )

            print(
                f"    Checkpoint type = "
                f"{type(ckpt).__name__}"
            )

            print(
                f"    Checkpoint keys = "
                f"{list(ckpt.keys())}"
            )


            print("\n[7] Kiểm tra model_state_dict...")

            assert "model_state_dict" in ckpt

            print("    ✓ model_state_dict tồn tại")


            print("\n[8] Kiểm tra R² compliance...")

            assert "r2_comp" in ckpt

            r2_comp = ckpt["r2_comp"]

            print(f"    r2_comp = {r2_comp}")


            print("\n[9] Kiểm tra metadata factors...")

            assert ckpt["n_factors"] == 3

            print(
                f"    n_factors = {ckpt['n_factors']}"
            )

            print(
                "\n✅ T06 PASS: Training loop hoàn thành "
                "và checkpoint hợp lệ."
            )


            print("\n[10] Dọn checkpoint test...")

            ckpt_path.unlink()

            print(
                f"    Đã xóa {ckpt_path}"
            )

        except Exception as e:

            print("\n❌ T06 FAIL!")
            print(f"    Error type    = {type(e).__name__}")
            print(f"    Error message = {e}")

            pytest.fail(
                f"Training loop crash với lỗi: {e}"
            )