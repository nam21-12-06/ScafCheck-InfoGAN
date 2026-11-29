"""Evaluates compliance surrogate predictions."""

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import build_dataloader
from src.models.surrogate import FEMSurrogate


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate the Surrogate CNN model on the full validation set."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/surrogate.pth",
        help="Path to the trained surrogate checkpoint (default: checkpoints/surrogate.pth).",
    )
    parser.add_argument("--split_manifest", default=None, help="Frozen geometry split; otherwise use checkpoint split")
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--csv",
        type=str,
        default="data/canonical_dataset/labels_kc.csv",
        help="Path to the canonical labels CSV (default: data/canonical_dataset/labels_kc.csv).",
    )
    parser.add_argument(
        "--images",
        type=str,
        default="data/canonical_dataset/images",
        help="Path to the canonical images directory (default: data/canonical_dataset/images).",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=256,
        help="Input image resolution matching surrogate training (default: 256).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Batch size for validation evaluation (default: 10).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use for evaluation (default: auto cuda/cpu).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )


    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = ROOT / checkpoint_path

    if not checkpoint_path.exists():
        print(f"Error: Checkpoint file not found at '{checkpoint_path}'.")
        print("Please train the model first via: python scripts/train_surrogate.py")
        sys.exit(1)

    print(f"Loading checkpoint from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)


    perm_mean = float(ckpt.get("perm_mean", 8566.9130859375))
    perm_std = float(ckpt.get("perm_std", 9016.5693359375))
    n_factors = int(ckpt.get("n_factors", 3))

    ckpt_r2_comp = float(ckpt.get("r2_comp", 0.0))
    ckpt_r2_perm = float(ckpt.get("r2_perm", 0.0))
    ckpt_r2_avg = float(ckpt.get("r2_avg", (ckpt_r2_comp + ckpt_r2_perm) / 2.0))


    model = FEMSurrogate(in_channels=1, base_ch=32, n_factors=n_factors).to(device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()


    csv_path = Path(args.csv)
    if not csv_path.is_absolute():
        csv_path = ROOT / csv_path

    images_path = Path(args.images)
    if not images_path.is_absolute():
        images_path = ROOT / images_path

    if not csv_path.exists():
        print(f"Error: CSV file not found at '{csv_path}'.")
        sys.exit(1)
    if not images_path.exists():
        print(f"Error: Images directory not found at '{images_path}'.")
        sys.exit(1)


    saved_split = ckpt.get("data_split", {})
    manifest = args.split_manifest or saved_split.get("manifest")
    val_loader = build_dataloader(
        csv_path=str(csv_path),
        image_dir=str(images_path),
        image_size=args.image_size,
        batch_size=args.batch_size,
        split=args.split,
        split_manifest=manifest,
        val_frac=saved_split.get("val_frac", .2),
        seed=saved_split.get("seed", 42),
        augment=False,
    )

    all_ids: List[str] = []
    all_comp_true: List[float] = []
    all_comp_pred: List[float] = []
    all_perm_true: List[float] = []
    all_perm_pred: List[float] = []

    print(f"\nEvaluating full validation set ({len(val_loader.dataset)} samples, batch size = {args.batch_size})...")


    pbar = tqdm(val_loader, desc="Evaluating Surrogate", unit="batch")
    with torch.no_grad():
        for batch in pbar:
            imgs = batch["image"].to(device)
            factors = batch["factors"].to(device)
            image_ids = batch["image_id"]

            true_comp = batch["compliance_log"].numpy()
            true_perm = batch["permeability_kc"].numpy()


            preds = model(imgs, factors).cpu().numpy()
            pred_comp = preds[:, 0]


            pred_perm = preds[:, 1] * perm_std + perm_mean

            all_ids.extend(image_ids)
            all_comp_true.extend(true_comp.tolist())
            all_comp_pred.extend(pred_comp.tolist())
            all_perm_true.extend(true_perm.tolist())
            all_perm_pred.extend(pred_perm.tolist())


            running_mae_c = float(np.mean(np.abs(np.array(all_comp_true) - np.array(all_comp_pred))))
            running_mae_p = float(np.mean(np.abs(np.array(all_perm_true) - np.array(all_perm_pred))))
            pbar.set_postfix({"MAE_comp": f"{running_mae_c:.4f}", "MAE_perm": f"{running_mae_p:.1f}"})


    comp_true = np.array(all_comp_true, dtype=np.float64)
    comp_pred = np.array(all_comp_pred, dtype=np.float64)
    perm_true = np.array(all_perm_true, dtype=np.float64)
    perm_pred = np.array(all_perm_pred, dtype=np.float64)

    total_samples = len(all_ids)


    r2_comp = float(r2_score(comp_true, comp_pred))
    r2_perm = float(r2_score(perm_true, perm_pred))
    r2_avg = float((r2_comp + r2_perm) / 2.0)

    mae_comp = float(mean_absolute_error(comp_true, comp_pred))
    mae_perm = float(mean_absolute_error(perm_true, perm_pred))

    rmse_comp = float(np.sqrt(mean_squared_error(comp_true, comp_pred)))
    rmse_perm = float(np.sqrt(mean_squared_error(perm_true, perm_pred)))

    mape_comp = float(np.mean(np.abs((comp_true - comp_pred) / comp_true)) * 100.0)
    mape_perm = float(np.mean(np.abs((perm_true - perm_pred) / perm_true)) * 100.0)


    print("\n" + "=" * 105)
    print(
        f"{'Idx':<4} | {'Image ID':<16} | {'True Comp (log)':<15} | {'Pred Comp (log)':<15} | "
        f"{'Comp Err':<10} | {'True Perm (KC)':<15} | {'Pred Perm (KC)':<15} | {'Perm Err':<10}"
    )
    print("=" * 105)

    for i in range(total_samples):
        c_t = comp_true[i]
        c_p = comp_pred[i]
        c_err = abs(c_t - c_p) / abs(c_t) * 100.0

        p_t = perm_true[i]
        p_p = perm_pred[i]
        p_err = abs(p_t - p_p) / abs(p_t) * 100.0

        print(
            f"{i + 1:02d}   | {all_ids[i]:<16} | {c_t:<15.4f} | {c_p:<15.4f} | "
            f"{c_err:<9.2f}% | {p_t:<15.1f} | {p_p:<15.1f} | {p_err:<9.2f}%"
        )

    print("=" * 105)


    print("\n" + "=" * 88)
    print(f"{'Surrogate Validation Scorecard (Total Samples: ' + str(total_samples) + ')':<88}")
    print("-" * 88)
    print(f"{'Metric':<25} | {'Compliance (-log10(J))':<25} | {'Permeability (KC)':<20} | {'Average / Combined':<20}")
    print("-" * 88)
    print(f"{'Empirical R^2':<25} | {r2_comp:<25.4f} | {r2_perm:<20.4f} | {r2_avg:<20.4f}")
    print(f"{'Checkpoint Stored R^2':<25} | {ckpt_r2_comp:<25.4f} | {ckpt_r2_perm:<20.4f} | {ckpt_r2_avg:<20.4f}")
    print(f"{'MAE':<25} | {mae_comp:<25.4f} | {mae_perm:<20.4f} | {'-':<20}")
    print(f"{'RMSE':<25} | {rmse_comp:<25.4f} | {rmse_perm:<20.4f} | {'-':<20}")
    print(f"{'MAPE':<25} | {f'{mape_comp:.2f}%':<25} | {f'{mape_perm:.2f}%':<20} | {'-':<20}")
    print("=" * 88 + "\n")


if __name__ == "__main__":
    main()
