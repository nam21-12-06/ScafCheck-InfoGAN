"""Builds the canonical scaffold image and label dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import (
    CANONICAL_FORMAT_VERSION,
    DensityPreprocessingSpec,
    density_summary,
    load_density_png,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_crop(text: str) -> tuple[int, int, int, int]:
    try:
        crop = tuple(int(x.strip()) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("crop must be left,top,right,bottom") from exc
    if len(crop) != 4:
        raise argparse.ArgumentTypeError("crop must contain four integers")
    return crop


def _read_labels(labels_path: Path) -> Tuple[List[Dict[str, str]], List[str]]:

    with labels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        if "image_id" not in fieldnames:
            raise ValueError(f"Labels CSV {labels_path} missing required 'image_id' column")
        label_rows = list(reader)
    if not label_rows:
        raise ValueError(f"Labels CSV {labels_path} is empty")
    return label_rows, fieldnames


def _strict_split(splits_path: Path, all_image_ids: List[str]) -> Dict[str, List[str]]:

    with splits_path.open("r", encoding="utf-8") as f:
        splits = json.load(f)
    for key in ("train", "val", "test"):
        if key not in splits:
            raise ValueError(f"Splits file {splits_path} missing required key '{key}'")

    all_split_ids = []
    for k in ("train", "val", "test"):
        ids = splits[k]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate IDs found within split '{k}' in {splits_path}")
        all_split_ids.extend(ids)

    if len(all_split_ids) != len(set(all_split_ids)):
        raise ValueError(f"Duplicate IDs across splits in {splits_path}")

    if set(all_split_ids) != set(all_image_ids):
        missing = set(all_image_ids) - set(all_split_ids)
        extra = set(all_split_ids) - set(all_image_ids)
        raise ValueError(
            f"Splits IDs do not match dataset image IDs 1-to-1. Missing: {missing}, Extra: {extra}"
        )
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Materialize canonical dataset with phase-correct porosity")
    parser.add_argument("--source", default="data/scaffold_dataset", help="Raw PNG source directory")
    parser.add_argument("--labels", default="data/labels.csv", help="Original input labels.csv path")
    parser.add_argument("--split", default="", help="Optional existing splits.json path")
    parser.add_argument("--output", default="data/canonical_dataset", help="Output canonical dataset directory")
    parser.add_argument("--crop", type=_parse_crop, default=(54, 54, 970, 970), help="ROI crop bounds")
    parser.add_argument("--image-size", type=int, default=256, help="Processing resolution")
    parser.add_argument("--resize-filter", choices=["bilinear", "bicubic", "lanczos", "nearest"], default="bilinear", help="Resampling filter")
    parser.add_argument("--expect-count", type=int, default=100, help="Expected number of PNG images")
    parser.add_argument("--seed", type=int, default=42, help="Train/val split random seed")
    parser.add_argument("--val-frac", type=float, default=0.2, help="Validation set fraction")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing output directory")
    args = parser.parse_args()

    source_dir = ROOT / args.source
    labels_path = ROOT / args.labels
    output_dir = ROOT / args.output


    if output_dir.exists() and not args.overwrite:
        raise FileExistsError(
            f"Output directory '{output_dir}' already exists. Pass --overwrite to update canonical dataset."
        )

    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Original labels CSV file not found: {labels_path}")


    label_rows, fieldnames = _read_labels(labels_path)
    if len(label_rows) != args.expect_count:
        raise ValueError(f"Expected {args.expect_count} images in labels, got {len(label_rows)}")


    label_by_id = {r["image_id"]: r for r in label_rows}
    if len(label_by_id) != len(label_rows):
        raise ValueError("Duplicate image_id values found in labels CSV")

    source_pngs = sorted([p for p in source_dir.iterdir() if p.suffix.lower() == ".png"])
    source_png_names = {p.name for p in source_pngs}


    if set(label_by_id.keys()) != source_png_names:
        missing_pngs = set(label_by_id.keys()) - source_png_names
        extra_pngs = source_png_names - set(label_by_id.keys())
        raise ValueError(
            f"One-to-one validation failed between labels and images directory. "
            f"Missing PNGs: {missing_pngs}, Extra PNGs: {extra_pngs}"
        )


    images_out = output_dir / "images"
    density_out = output_dir / "density"
    images_out.mkdir(parents=True, exist_ok=True)
    density_out.mkdir(parents=True, exist_ok=True)

    derived_fields = [
        "source_porosity_legacy",
        "porosity",
        "solid_fraction_density",
        "porosity_density",
        "solid_fraction_threshold_0_5",
        "porosity_threshold_0_5",
    ]

    out_fields = fieldnames.copy()
    for df in derived_fields:
        if df not in out_fields:
            out_fields.append(df)

    spec = DensityPreprocessingSpec(
        source_solid_is_bright=True,
        crop_xyxy=args.crop,
        image_size=args.image_size,
        resize_filter=args.resize_filter,
    )
    print(f"Materializing canonical dataset from {source_dir} -> {output_dir}")
    print(f"Spec: crop={spec.crop_xyxy} | size={spec.image_size}x{spec.image_size} | filter={spec.resize_filter}")

    entries = []
    final_rows = []

    for row in label_rows:
        img_id = row["image_id"]
        raw_img_path = source_dir / img_id


        rho = load_density_png(raw_img_path, spec)
        cropped_im = Image.fromarray((rho * 255.0).astype(np.uint8), mode="L")


        cropped_img_path = images_out / raw_img_path.name
        cropped_im.save(cropped_img_path, format="PNG")


        npy_path = density_out / f"{raw_img_path.stem}.npy"
        np.save(npy_path, rho, allow_pickle=False)

        summary = density_summary(rho)
        phase_correct_porosity = summary["porosity_density"]
        legacy_porosity = row.get("porosity", "")

        rel_density_posix = f"density/{npy_path.name}"

        entries.append({
            "image_id": raw_img_path.name,
            "density_file": rel_density_posix,
            "raw_sha256": _sha256(raw_img_path),
            "cropped_sha256": _sha256(cropped_img_path),
            "density_sha256": _sha256(npy_path),
            "porosity": phase_correct_porosity,
            **summary,
        })

        out_row = dict(row)
        out_row["source_porosity_legacy"] = legacy_porosity
        out_row["porosity"] = f"{phase_correct_porosity:.6f}"
        out_row.update({k: f"{v:.6f}" for k, v in summary.items()})
        final_rows.append(out_row)


    with (output_dir / "labels.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(final_rows)


    image_ids = [r["image_id"] for r in final_rows]
    split_src = Path(args.split) if args.split else output_dir / "splits.json"
    splits_dst = output_dir / "splits.json"

    if split_src.exists() and split_src.resolve() != splits_dst.resolve():
        splits = _strict_split(split_src, image_ids)
        shutil.copy2(split_src, splits_dst)
    elif splits_dst.exists():
        splits = _strict_split(splits_dst, image_ids)
    else:
        rng = np.random.RandomState(args.seed)
        perm = rng.permutation(len(image_ids)).tolist()
        n_val = max(1, int(round(len(image_ids) * args.val_frac)))
        val_indices = perm[:n_val]
        train_indices = perm[n_val:]
        splits = {
            "train": [image_ids[i] for i in train_indices],
            "val": [image_ids[i] for i in val_indices],
            "test": [],
        }
        with splits_dst.open("w", encoding="utf-8") as f:
            json.dump(splits, f, indent=2)


    source_split_hash = _sha256(splits_dst) if splits_dst.exists() else None
    manifest = {
        "format_version": CANONICAL_FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_root": str(source_dir),
        "source_labels": str(labels_path),
        "source_split_sha256": source_split_hash,
        "preprocessing": spec.as_dict(),
        "boundary_protocol": "raster_proxy_top_bottom_anchor_bands_not_comsol_bc",
        "phase_contract": {"rho_one": "solid", "rho_zero": "void"},
        "item_count": len(entries),
        "split_counts": {k: len(v) if isinstance(v, list) else 0 for k, v in splits.items()},
        "entries": entries,
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"[OK] Materialized canonical dataset at: {output_dir}")
    print(f"  - Cropped images: {images_out}")
    print(f"  - Density arrays: {density_out}")
    print(f"  - Labels file   : {output_dir / 'labels.csv'}")
    print(f"  - Manifest file : {output_dir / 'manifest.json'} (with provenance & preprocessing spec)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
