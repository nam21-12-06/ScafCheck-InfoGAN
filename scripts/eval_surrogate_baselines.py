"""Compares image and metadata compliance predictors."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import BoneScaffoldDataset
from src.evaluation.protocol import sha256_file, write_json
from src.models.surrogate import FEMSurrogate

CSV = "data/canonical_dataset/labels_kc.csv"
IMAGES = "data/canonical_dataset/images"
MANIFEST = "data/canonical_dataset/splits_geometry_v1.json"
DEFAULT_CKPTS = ["checkpoints/surrogate.pth", "checkpoints/surrogate_geometry_grouped_normfix.pth"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoints", nargs="*", default=DEFAULT_CKPTS)
    p.add_argument("--split_manifest", default=MANIFEST)
    p.add_argument("--splits", nargs="+", default=["val", "test"])
    p.add_argument("--n_permutations", type=int, default=50)
    p.add_argument("--output_dir", default="outputs/surrogate_baselines")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def load(split, manifest, image_size=256):
    ds = BoneScaffoldDataset(csv_path=str(ROOT / CSV), image_dir=str(ROOT / IMAGES), image_size=image_size,
                             split=split, augment=False, split_manifest=str(ROOT / manifest))
    items = [ds[i] for i in range(len(ds))]
    return {
        "ids": [it["image_id"] for it in items],
        "images": torch.stack([it["image"] for it in items]),
        "factors": torch.stack([it["factors"] for it in items]),
        "comp": np.array([float(it["compliance_log"]) for it in items]),
        "perm": np.array([float(it["permeability_kc"]) for it in items]),
    }


def physical_rel_error(log_true, log_pred):
    c_true, c_pred = 10.0 ** (-log_true), 10.0 ** (-log_pred)
    rel = np.abs(c_pred - c_true) / c_true
    return {"median": float(np.median(rel)), "mean": float(rel.mean()), "max": float(rel.max())}


def scores(y, yhat):
    return {"r2": float(r2_score(y, yhat)), "mae": float(mean_absolute_error(y, yhat))}


@torch.no_grad()
def predict(model, images, factors, perm_mean, perm_std):
    out = model(images, factors).cpu().numpy()
    return out[:, 0], out[:, 1] * perm_std + perm_mean


def main(argv=None):
    args = parse_args(argv)
    out_dir = ROOT / args.output_dir
    if out_dir.exists() and any(out_dir.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out_dir} exists; pass --overwrite")
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((ROOT / args.split_manifest).read_text(encoding="utf-8"))
    groups = {str(k): str(v) for k, v in manifest["geometry_groups"].items()}

    train = load("train", args.split_manifest)
    X_train = train["factors"].numpy()
    baselines = {
        "constant_train_mean": None,
        "metadata_linear": make_pipeline(StandardScaler(), Ridge(alpha=1e-3)),
        "metadata_quadratic": make_pipeline(PolynomialFeatures(2), StandardScaler(), Ridge(alpha=1e-3)),
    }
    for model in baselines.values():
        if model is not None:
            model.fit(X_train, train["comp"])

    report = {"manifest": args.split_manifest, "manifest_sha256": sha256_file(ROOT / args.split_manifest),
              "n_train": len(train["ids"]), "splits": {}}
    for split in args.splits:
        data = load(split, args.split_manifest)
        X = data["factors"].numpy()
        split_report = {"n": len(data["ids"]), "n_geometry_groups": len({groups[i] for i in data["ids"]}),
                        "baselines": {}, "checkpoints": {}}
        for name, model in baselines.items():
            pred = np.full_like(data["comp"], train["comp"].mean()) if model is None else model.predict(X)
            split_report["baselines"][name] = {"compliance_log": scores(data["comp"], pred),
                                               "compliance_physical_rel_error": physical_rel_error(data["comp"], pred)}
        split_groups = {groups[i] for i in data["ids"]}

        for ckpt_rel in args.checkpoints:
            ckpt_path = ROOT / ckpt_rel
            if not ckpt_path.exists():
                split_report["checkpoints"][ckpt_rel] = {"error": "missing"}
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = FEMSurrogate(in_channels=1, base_ch=32, n_factors=int(ckpt.get("n_factors", 3)))
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            model.eval()
            pm, ps = float(ckpt.get("perm_mean", 8566.9130859375)), float(ckpt.get("perm_std", 9016.5693359375))

            saved = ckpt.get("data_split", {}) or {}
            own_manifest = saved.get("manifest")
            own_train = BoneScaffoldDataset(
                csv_path=str(ROOT / CSV), image_dir=str(ROOT / IMAGES), image_size=256, split="train",
                val_frac=saved.get("val_frac", 0.2), seed=saved.get("seed", 42), augment=False,
                split_manifest=(own_manifest if isinstance(own_manifest, dict)
                                else str(ROOT / own_manifest) if own_manifest else None))
            own_train_ids = [labels["image_id"] for _, labels in own_train.samples]
            leaked = sorted(set(own_train_ids) & set(data["ids"]))
            leaked_groups = sorted(split_groups & {groups[i] for i in own_train_ids})

            comp, perm = predict(model, data["images"], data["factors"], pm, ps)
            rng = np.random.default_rng(0)
            perm_r2 = []
            for _ in range(args.n_permutations):
                order = rng.permutation(len(data["ids"]))
                c_shuf, _ = predict(model, data["images"][order], data["factors"], pm, ps)
                perm_r2.append(r2_score(data["comp"], c_shuf))
            mean_factors = torch.from_numpy(X_train.mean(0, keepdims=True)).float().expand_as(data["factors"])
            c_nometa, _ = predict(model, data["images"], mean_factors, pm, ps)
            split_report["checkpoints"][ckpt_rel] = {
                "sha256": sha256_file(ckpt_path),
                "trained_on": ("embedded geometry manifest" if isinstance(own_manifest, dict)
                               else f"manifest:{own_manifest}") if own_manifest else
                              f"row split val_frac={saved.get('val_frac', 0.2)} seed={saved.get('seed', 42)}",
                "split_images_in_own_training_set": len(leaked),
                "split_geometry_groups_in_own_training_set": len(leaked_groups),
                "compliance_log": scores(data["comp"], comp),
                "compliance_physical_rel_error": physical_rel_error(data["comp"], comp),
                "permeability_kc_proxy": scores(data["perm"], perm),
                "image_permutation_compliance_r2": {"mean": float(np.mean(perm_r2)), "std": float(np.std(perm_r2)),
                                                    "n": args.n_permutations},
                "metadata_replaced_by_train_mean_compliance_r2": float(r2_score(data["comp"], c_nometa)),
            }
        report["splits"][split] = split_report

    write_json(out_dir / "report.json", report)
    lines = ["# Surrogate vs baselines (geometry-group split)", "",
             "Compliance target is -log10(C). Baselines are fitted on the group-train split only.",
             "Physical error = median |C_pred - C| / C.", ""]
    for split, rep in report["splits"].items():
        lines += [f"## {split} (n={rep['n']}, {rep['n_geometry_groups']} geometry groups)", "",
                  "| Model | R² log C | Median phys. error | Perm-test R² | Metadata→mean R² | Leakage (groups) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, b in rep["baselines"].items():
            lines.append(f"| {name} | {b['compliance_log']['r2']:.3f} | "
                         f"{100*b['compliance_physical_rel_error']['median']:.1f}% | – | – | – |")
        for name, c in rep["checkpoints"].items():
            if "error" in c:
                continue
            lines.append(f"| CNN `{Path(name).name}` | {c['compliance_log']['r2']:.3f} | "
                         f"{100*c['compliance_physical_rel_error']['median']:.1f}% | "
                         f"{c['image_permutation_compliance_r2']['mean']:.3f} | "
                         f"{c['metadata_replaced_by_train_mean_compliance_r2']:.3f} | "
                         f"{c['split_geometry_groups_in_own_training_set']}/{rep['n_geometry_groups']} |")
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return report


if __name__ == "__main__":
    main()
