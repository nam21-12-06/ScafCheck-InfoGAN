"""Evaluates generated scaffolds with held-out references and confidence intervals."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.data.dataset import BoneScaffoldDataset
from src.evaluation.protocol import (
    GEOMETRY_COLUMNS, SCHEMA_VERSION, bootstrap_mean_ci, generate, make_latents,
    memorisation_summary, nearest_neighbour, per_sample_geometry, q_mig, q_recovery, sha256_file,
    unique_topology_pixel_ratio, write_json,
)
from src.models.discriminator import Discriminator
from src.models.generator import Generator
from src.models.q_network import QNetwork

DEFAULT_MANIFEST = "data/canonical_dataset/splits_geometry_v1.json"


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--generator", choices=["raw", "ema"], default="raw",
                   help="ema uses g_ema_state_dict (train.ema_decay > 0); report raw and ema on the same latents")
    p.add_argument("--config", default=None,
                   help="YAML used only when the checkpoint has no saved 'config' (e.g. b0_baseline)")
    p.add_argument("--reference_split", default="test", choices=["val", "test"],
                   help="Held-out real split from the geometry-group manifest (default: test)")
    p.add_argument("--split_manifest", default=DEFAULT_MANIFEST)
    p.add_argument("--n_samples", type=int, default=512)
    p.add_argument("--latent_seed", type=int, default=20260911,
                   help="Use a different seed for validation (e.g. 20260910) and final test")
    p.add_argument("--batch_size", type=int, default=None,
                   help="Generation/Q batch; defaults to the training batch size (minibatch-stddev)")
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--mig_repeats", type=int, default=4,
                   help="Extra independent latent tuples used only for Q-MIG variability")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output_dir", default=None)
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args(argv)


def resolve_config(ckpt: dict, config_path):
    if ckpt.get("config"):
        return ckpt["config"], "checkpoint"
    if not config_path:
        raise ValueError("Checkpoint has no saved config; pass --config with the YAML it was trained with")
    path = Path(config_path)
    path = path if path.is_absolute() else ROOT / path
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh), f"yaml:{config_path}"


def load_models(ckpt: dict, cfg: dict, device: torch.device, generator: str = "raw"):
    m, d = cfg.get("model", {}), cfg.get("data", {})
    image_size = int(d.get("image_size", 256))
    G = Generator(z_dim=m.get("z_dim", 64), c_cat=m.get("c_cat", 3), c_cont=m.get("c_cont", 3),
                  image_size=image_size, base_ch=m.get("g_base_ch", 64)).to(device)
    D = Discriminator(in_channels=1, base_ch=m.get("d_base_ch", 64), n_layers=m.get("d_n_layers", 4),
                      use_spectral_norm=m.get("use_spectral_norm", True),
                      minibatch_stddev=m.get("minibatch_stddev", True)).to(device)
    with torch.no_grad():
        feat_ch = D(torch.zeros(1, 1, image_size, image_size, device=device))[1].size(1)
    Q = QNetwork(in_features=feat_ch, c_cat=m.get("c_cat", 3), c_cont=m.get("c_cont", 3),
                 hidden_ch=m.get("q_hidden_ch", 128)).to(device)
    for name, model in (("g", G), ("d", D), ("q", Q)):
        key = "g_ema" if (name == "g" and generator == "ema") else name
        state = ckpt.get(f"{key}_state_dict") or ckpt.get(f"{key.upper()}_state_dict")
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint lacks {name.upper()} weights")
        model.load_state_dict(state, strict=True)
    for model in (G, D, Q):
        model.eval()
    return G, D, Q, image_size


def load_split(cfg: dict, split: str, image_size: int, manifest):
    d = cfg.get("data", {})
    ds = BoneScaffoldDataset(
        csv_path=str(ROOT / d.get("csv_path", "data/canonical_dataset/labels_kc.csv")),
        image_dir=str(ROOT / d.get("image_dir", "data/canonical_dataset/images")),
        image_size=image_size, split=split, val_frac=float(d.get("val_frac", 0.2)),
        seed=int(d.get("seed", 42)), augment=False, split_manifest=manifest,
    )
    rho = torch.stack([torch.from_numpy(a.copy()).float()[None] for a in ds._cache])
    ids = [labels["image_id"] for _, labels in ds.samples]
    return rho, ids


def gan_training_images(cfg: dict, image_size: int):

    d = cfg.get("data", {})
    manifest = d.get("split_manifest")
    manifest_path = str(ROOT / manifest) if manifest else None
    rho, ids = load_split(cfg, "train", image_size, manifest_path)
    rule = f"manifest:{manifest}" if manifest else f"row split val_frac={d.get('val_frac', 0.2)} seed={d.get('seed', 42)}"
    return rho, ids, rule


def write_csv(path: Path, rows, columns):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in columns})


def save_grid(rho: torch.Tensor, path: Path, n: int = 16):
    imgs = (rho[:n, 0].numpy() * 255).clip(0, 255).astype(np.uint8)
    side = int(np.ceil(np.sqrt(len(imgs))))
    h, w = imgs.shape[1:]
    canvas = np.full((side * (h + 2), side * (w + 2)), 128, dtype=np.uint8)
    for k, img in enumerate(imgs):
        r, c = divmod(k, side)
        canvas[r * (h + 2) + 1:r * (h + 2) + 1 + h, c * (w + 2) + 1:c * (w + 2) + 1 + w] = img
    Image.fromarray(canvas).save(path)


def summarise(records, columns, n_boot, seed):
    return {col: bootstrap_mean_ci([r[col] for r in records], n_boot=n_boot, seed=seed) for col in columns}


def main(argv=None):
    args = parse_args(argv)
    t0 = time.perf_counter()
    device = torch.device(args.device)
    ckpt_path = Path(args.checkpoint)
    ckpt_path = ckpt_path if ckpt_path.is_absolute() else ROOT / ckpt_path
    run = ckpt_path.parent.name
    out = Path(args.output_dir) if args.output_dir else ROOT / "outputs" / run / "eval_ci" / (
        args.reference_split if args.generator == "raw" else f"{args.reference_split}_ema")
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        raise FileExistsError(f"{out} exists; pass --overwrite or choose --output_dir")
    out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg, config_source = resolve_config(ckpt, args.config)
    G, D, Q, image_size = load_models(ckpt, cfg, device, args.generator)
    batch_size = args.batch_size or int(cfg.get("train", {}).get("batch_size", 8))

    manifest_path = ROOT / args.split_manifest
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    ref_rho, ref_ids = load_split(cfg, args.reference_split, image_size, str(manifest_path))
    train_rho, train_ids, train_rule = gan_training_images(cfg, image_size)

    image_to_group = {str(k): str(v) for k, v in (manifest.get("geometry_groups") or {}).items()}
    train_groups = {image_to_group.get(i) for i in train_ids} - {None}
    overlap_ids = sorted(set(ref_ids) & set(train_ids))
    overlap_geom = sorted(i for i in ref_ids if image_to_group.get(i) in train_groups)

    latents = make_latents(args.n_samples, G.z_dim, G.c_cat, G.c_cont, args.latent_seed)
    latents.save(out / "latents.npz")
    fake, cat_pred, cont_pred = generate(G, D, Q, latents, batch_size=batch_size, device=device)

    fake_records = per_sample_geometry(fake)
    real_records = per_sample_geometry(ref_rho)
    nn_fake = nearest_neighbour(fake, train_rho)
    nn_real = nearest_neighbour(ref_rho, train_rho)
    for k, rec in enumerate(fake_records):
        rec.update({"sample": k, "cat": int(latents.cat[k]), "cat_pred": int(cat_pred[k]),
                    **{f"c{j+1}": float(latents.cont[k, j]) for j in range(G.c_cont)},
                    **{f"c{j+1}_pred": float(cont_pred[k, j]) for j in range(G.c_cont)},
                    "nearest_train_id": train_ids[int(nn_fake["index"][k])],
                    "nearest_train_thumb_mse": float(nn_fake["mse"][k]),
                    "nearest_train_iou": float(nn_fake["iou"][k])})
    for k, rec in enumerate(real_records):
        rec.update({"image_id": ref_ids[k], "nearest_train_id": train_ids[int(nn_real["index"][k])],
                    "nearest_train_thumb_mse": float(nn_real["mse"][k]),
                    "nearest_train_iou": float(nn_real["iou"][k])})


    train_group_arr = np.array([image_to_group.get(i) for i in train_ids], dtype=object)
    other = {"mse": [], "index": [], "iou": []}
    for k, rid in enumerate(ref_ids):
        keep = np.flatnonzero(train_group_arr != image_to_group.get(rid))
        if keep.size == 0:
            continue
        sub = nearest_neighbour(ref_rho[k:k + 1], train_rho[keep])
        other["mse"].append(sub["mse"][0])
        other["index"].append(int(keep[sub["index"][0]]))
        other["iou"].append(sub["iou"][0])
    nn_real_other = {key: np.asarray(val) for key, val in other.items()}

    repeat_migs = []
    for r in range(args.mig_repeats):
        lat = make_latents(args.n_samples, G.z_dim, G.c_cat, G.c_cont, args.latent_seed + 1000 * (r + 1))
        _, cat_r, cont_r = generate(G, D, Q, lat, batch_size=batch_size, device=device)
        repeat_migs.append(q_mig(lat.cat, cat_r, lat.cont, cont_r)[0])
    q = q_recovery(latents.cat, cat_pred, latents.cont, cont_pred, repeat_migs=repeat_migs)
    metrics = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": str(ckpt_path.relative_to(ROOT)) if ckpt_path.is_relative_to(ROOT) else str(ckpt_path),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "checkpoint_step": ckpt.get("step"),
        "config_source": config_source,
        "generator": args.generator,
        "training_loss_config": (cfg.get("loss") or {}),
        "latents": {"seed": args.latent_seed, "n": args.n_samples, "sha256": latents.sha256},
        "batch_size": batch_size, "device": str(device), "n_boot": args.n_boot,
        "reference": {
            "split": args.reference_split, "manifest": args.split_manifest,
            "manifest_sha256": sha256_file(manifest_path), "n_real": len(ref_ids),
            "gan_training_rule": train_rule, "n_gan_training_images": len(train_ids),
            "reference_images_in_gan_training_set": len(overlap_ids),
            "reference_images_whose_geometry_group_is_in_gan_training_set": len(overlap_geom),
            "warning": (None if not overlap_geom else
                        "Held-out reference is NOT independent of this GAN's training data; "
                        "report fake-vs-real comparisons as in-distribution, not held-out."),
        },
        "geometry_scope": "raster proxy at threshold 0.5, anchor bands 25%; not COMSOL boundary conditions",
        "fake": summarise(fake_records, GEOMETRY_COLUMNS, args.n_boot, 1),
        "real_reference": summarise(real_records, GEOMETRY_COLUMNS, args.n_boot, 2),
        "diversity": {
            "unique_topology_pixel_1pct": unique_topology_pixel_ratio(fake),
            "unique_topology_pixel_1pct_real_reference": unique_topology_pixel_ratio(ref_rho),
        },
        "memorisation": {
            "fake_vs_gan_train": memorisation_summary(nn_fake),
            "real_reference_vs_gan_train": memorisation_summary(nn_real),
            "real_reference_vs_gan_train_other_geometry_groups": (
                memorisation_summary(nn_real_other) if len(nn_real_other["mse"]) else None),
            "note": "Novelty baseline = real reference vs training images of OTHER geometry groups. "
                    "A fake near-copy rate far above that baseline indicates copying of training scaffolds.",
        },
        "q_recovery": q,
        "wall_seconds": None,
    }
    try:
        from scripts.eval_gan import calculate_unique_topology_ratio
        metrics["diversity"]["unique_topology_iou_0.92_percent"] = calculate_unique_topology_ratio(fake)
    except Exception as exc:
        metrics["diversity"]["unique_topology_iou_0.92_percent"] = None
        metrics["diversity"]["iou_metric_error"] = repr(exc)

    fake_cols = ["sample", "cat", "cat_pred"] + [f"c{j+1}" for j in range(G.c_cont)] + \
        [f"c{j+1}_pred" for j in range(G.c_cont)] + list(GEOMETRY_COLUMNS) + \
        ["nearest_train_id", "nearest_train_thumb_mse", "nearest_train_iou"]
    write_csv(out / "per_sample.csv", fake_records, fake_cols)
    write_csv(out / "real_reference.csv", real_records,
              ["image_id"] + list(GEOMETRY_COLUMNS) + ["nearest_train_id", "nearest_train_thumb_mse", "nearest_train_iou"])
    save_grid(fake, out / "fake_grid.png")
    metrics["wall_seconds"] = round(time.perf_counter() - t0, 1)
    write_json(out / "metrics.json", metrics)

    f, r = metrics["fake"], metrics["real_reference"]
    fmt = lambda s: f"{100*s['mean']:.1f}% [{100*s['ci_low']:.1f}, {100*s['ci_high']:.1f}]"
    print(f"[{run}] n_fake={args.n_samples} n_real={len(ref_ids)} ({args.reference_split}); latents {latents.sha256[:12]}")
    for col in ("validity_morphology", "validity_strict", "solid_span_axis0", "pore_span_axis1", "physical_proxy_valid"):
        print(f"  {col:22s} fake {fmt(f[col]):24s} real {fmt(r[col])}")
    rep = q["q_mig_over_latent_tuples"]
    print(f"  Q-MIG {q['q_mig']:.4f} (over {rep['n_tuples']} latent tuples: mean {rep['mean']:.4f}, "
          f"range [{rep['min']:.4f}, {rep['max']:.4f}]) shuffle {q['q_mig_shuffle_baseline']:.4f}; "
          f"cont R2 {[round(v, 3) if v is not None else None for v in q['cont_recovery_r2']]}")
    mem = metrics["memorisation"]
    base = mem["real_reference_vs_gan_train_other_geometry_groups"]
    print(f"  near-copies (IoU>=0.90 to a training image): fake "
          f"{100*mem['fake_vs_gan_train']['fraction_iou_to_nearest_at_least_0.90']:.1f}% vs novelty baseline "
          + (f"{100*base['fraction_iou_to_nearest_at_least_0.90']:.1f}%" if base else "N/A"))
    if metrics["reference"]["warning"]:
        print("  WARNING:", metrics["reference"]["warning"])
    print(f"  wrote {out}")
    return metrics


if __name__ == "__main__":
    main()
