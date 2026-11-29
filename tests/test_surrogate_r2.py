"""Tests surrogate checkpoint metrics and validation R2."""

from pathlib import Path
import pytest
import torch


def test_surrogate_checkpoint_metrics():
    checkpoint_path = Path("checkpoints/surrogate.pth")
    if not checkpoint_path.exists():
        pytest.skip("Trained surrogate checkpoint not found at checkpoints/surrogate.pth")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    assert "r2_comp" in ckpt, "Checkpoint is missing key 'r2_comp'"
    assert "r2_perm" in ckpt, "Checkpoint is missing key 'r2_perm'"
    assert "r2_avg" in ckpt, "Checkpoint is missing key 'r2_avg'"

    r2_perm = ckpt["r2_perm"]
    r2_avg = ckpt["r2_avg"]

    assert r2_perm >= 0.90, f"R^2 Permeability ({r2_perm:.4f}) did not achieve 0.90 threshold"
    assert r2_avg >= 0.75, f"R^2 Average ({r2_avg:.4f}) did not achieve 0.75 threshold"


def test_surrogate_empirical_evaluation():
    from sklearn.metrics import r2_score
    from src.models.surrogate import FEMSurrogate
    from src.data.dataset import build_dataloader

    checkpoint_path = Path("checkpoints/surrogate.pth")
    csv_path = Path("data/canonical_dataset/labels_kc.csv")
    img_dir = Path("data/canonical_dataset/images")

    if not checkpoint_path.exists():
        pytest.skip("Trained surrogate checkpoint not found at checkpoints/surrogate.pth")
    if not csv_path.exists() or not img_dir.exists():
        pytest.skip("Canonical dataset not found in data/canonical_dataset/")

    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    perm_mean = float(ckpt.get("perm_mean", 8566.913))
    perm_std = float(ckpt.get("perm_std", 9016.569))
    n_factors = int(ckpt.get("n_factors", 3))

    model = FEMSurrogate(in_channels=1, base_ch=32, n_factors=n_factors).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    loader = build_dataloader(
        csv_path=str(csv_path),
        image_dir=str(img_dir),
        image_size=256,
        batch_size=10,
        split="val",
        val_frac=0.2,
        seed=42,
        augment=False,
    )

    comp_true, comp_pred = [], []
    perm_true, perm_pred = [], []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            factors = batch["factors"].to(device)
            preds = model(imgs, factors).cpu().numpy()

            comp_true.extend(batch["compliance_log"].numpy())
            comp_pred.extend(preds[:, 0])
            perm_true.extend(batch["permeability_kc"].numpy())
            perm_pred.extend(preds[:, 1] * perm_std + perm_mean)

    r2_c = float(r2_score(comp_true, comp_pred))
    r2_p = float(r2_score(perm_true, perm_pred))
    r2_avg = (r2_c + r2_p) / 2.0

    assert len(comp_true) == 20, f"Expected 20 validation samples, got {len(comp_true)}"
    assert r2_c >= 0.70, f"Empirical R^2 Compliance ({r2_c:.4f}) < 0.70"
    assert r2_p >= 0.90, f"Empirical R^2 Permeability ({r2_p:.4f}) < 0.90"
    assert r2_avg >= 0.75, f"Empirical R^2 Average ({r2_avg:.4f}) < 0.75"
