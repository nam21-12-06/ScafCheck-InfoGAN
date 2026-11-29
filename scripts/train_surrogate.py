"""Trains the image-based compliance surrogate."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import os
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import r2_score

from src.data.dataset import build_dataloader
from src.models.surrogate import FEMSurrogate


def fit_target_transform(loader) -> tuple[float, float]:

    if loader.dataset.split != "train":
        raise ValueError("Target normalization must be fitted on the training split only")
    perm_all = np.asarray(
        [labels["permeability_kc"] for _, labels in loader.dataset.samples],
        dtype=np.float64,
    )
    if perm_all.size == 0 or not np.isfinite(perm_all).all():
        raise ValueError("Training permeability labels must be nonempty and finite")

    perm_mean = float(np.mean(perm_all))
    perm_std = float(np.std(perm_all))
    if perm_std < 1e-6:
        perm_std = 1.0

    return perm_mean, perm_std


def evaluate(model, loader, perm_mean: float, perm_std: float, device) -> tuple[float, float, float]:

    model.eval()
    preds_comp_list, preds_perm_list = [], []
    comp_true_list, perm_true_list = [], []

    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            factors = batch["factors"].to(device)
            preds = model(imgs, factors).cpu().numpy()


            pred_comp = preds[:, 0]
            pred_perm = preds[:, 1] * perm_std + perm_mean

            preds_comp_list.append(pred_comp)
            preds_perm_list.append(pred_perm)
            comp_true_list.append(batch["compliance_log"].numpy())
            perm_true_list.append(batch["permeability_kc"].numpy())

    preds_comp = np.concatenate(preds_comp_list, axis=0)
    preds_perm = np.concatenate(preds_perm_list, axis=0)
    comp_true = np.concatenate(comp_true_list, axis=0)
    perm_true = np.concatenate(perm_true_list, axis=0)

    r2_comp = float(r2_score(comp_true, preds_comp))
    r2_perm = float(r2_score(perm_true, preds_perm))
    r2_avg = (r2_comp + r2_perm) / 2.0

    return r2_comp, r2_perm, r2_avg


def train(
    csv_path: str = "data/canonical_dataset/labels_kc.csv",
    image_dir: str = "data/canonical_dataset/images",
    checkpoint_path: str = "checkpoints/surrogate.pth",
    epochs: int = 800,
    batch_size: int = 16,
    lr: float = 1e-3,
    image_size: int = 256,
    seed: int = 42,
    split_manifest: str | None = None,
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)
    if split_manifest and Path(checkpoint_path).exists():
        raise FileExistsError("Grouped training requires a new checkpoint path; preserve the existing checkpoint")
    split_metadata = json.loads(Path(split_manifest).read_text(encoding="utf-8")) if split_manifest else None
    print(f"Device: {device}")


    train_loader = build_dataloader(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=image_size,
        batch_size=batch_size,
        split="train",
        val_frac=0.2,
        seed=seed,
        augment=False,
        split_manifest=split_manifest,
    )
    val_loader = build_dataloader(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=image_size,
        batch_size=batch_size,
        split="val",
        val_frac=0.2,
        seed=seed,
        split_manifest=split_manifest,
    )


    perm_mean, perm_std = fit_target_transform(train_loader)
    print(f"[Train Stats] Permeability Z-Score: mean={perm_mean:.2f}, std={perm_std:.2f}")


    model = FEMSurrogate(in_channels=1, base_ch=32, n_factors=3).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_r2_comp = -float("inf")
    best_r2_avg = -float("inf")
    os.makedirs(Path(checkpoint_path).parent, exist_ok=True)


    print(f"\n[TRAIN] Starting Surrogate CNN training ({epochs} epochs)...")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            imgs = batch["image"].to(device)
            factors = batch["factors"].to(device)
            comp_target = batch["compliance_log"].to(device)
            perm_raw = batch["permeability_kc"].to(device)


            perm_z = (perm_raw - perm_mean) / perm_std

            optimizer.zero_grad()
            preds = model(imgs, factors)


            loss_comp = F.mse_loss(preds[:, 0], comp_target)
            loss_perm = F.mse_loss(preds[:, 1], perm_z)
            loss = 2.0 * loss_comp + loss_perm

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        scheduler.step()
        train_loss /= max(1, n_batches)


        if epoch % 50 == 0 or epoch == epochs:
            r2_comp, r2_perm, r2_avg = evaluate(model, val_loader, perm_mean, perm_std, device)
            print(
                f"Epoch [{epoch:3d}/{epochs}] | Train Loss: {train_loss:.4f} | "
                f"Val R2 Comp: {r2_comp:.4f} | Val R2 Perm: {r2_perm:.4f} | R2 Avg: {r2_avg:.4f}"
            )


            if r2_comp > best_r2_comp:
                best_r2_comp = r2_comp
                best_r2_avg = r2_avg
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "epoch": epoch,
                        "r2_comp": r2_comp,
                        "r2_perm": r2_perm,
                        "r2_avg": r2_avg,
                        "perm_mean": perm_mean,
                        "perm_std": perm_std,
                        "n_factors": 3,
                        "data_split": {"manifest": split_metadata, "seed": seed,
                                       "val_frac": .2, "image_size": image_size,
                                       "csv_path": csv_path, "image_dir": image_dir},
                    },
                    checkpoint_path,
                )

    print(f"\n[DONE] Training complete! Model saved at: {checkpoint_path}")
    print(f"   Best Val R2 Comp: {best_r2_comp:.4f} | Best R2 Avg: {best_r2_avg:.4f}")
    if best_r2_comp >= 0.85:
        print("[SUCCESS] MET TARGET METRIC: R2 > 0.85")
    else:
        print("[INFO] Checkpoint training completed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train surrogate with an optional frozen geometry split")
    parser.add_argument("--split_manifest", default=None)
    parser.add_argument("--checkpoint", default="checkpoints/surrogate.pth")
    args = parser.parse_args()
    train(split_manifest=args.split_manifest, checkpoint_path=args.checkpoint)
