"""Derives Kozeny-Carman permeability proxy labels."""

from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from src.data.preprocessing import (
    DensityPreprocessingSpec,
    load_canonical_density,
    load_density_png,
)


def kozeny_carman(rho: np.ndarray) -> tuple[float, float, float]:


    eps = float(np.clip(1.0 - rho.mean(), 1e-3, 1.0 - 1e-3))


    gx = np.abs(np.diff(rho, axis=1)).mean()
    gy = np.abs(np.diff(rho, axis=0)).mean()
    surface_area = float(gx + gy + 1e-4)


    k = (eps ** 3) / ((surface_area ** 2) * ((1.0 - eps) ** 2) + 1e-6)
    return k, eps, surface_area


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate new labels_kc.csv with Kozeny-Carman permeability")
    parser.add_argument("--labels", default="data/canonical_dataset/labels.csv", help="Input canonical labels CSV path")
    parser.add_argument("--dataset", default="data/canonical_dataset/images", help="Cropped canonical images directory")
    parser.add_argument("--output", default="data/canonical_dataset/labels_kc.csv", help="Output NEW labels_kc.csv path")
    parser.add_argument("--image-size", type=int, default=256, help="Processing image size")
    args = parser.parse_args()

    labels_path = ROOT / args.labels
    dataset_dir = ROOT / args.dataset
    output_path = ROOT / args.output

    if not labels_path.exists():
        raise FileNotFoundError(f"Input labels file not found: {labels_path}")
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    with labels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        label_rows = list(reader)
        fieldnames = list(reader.fieldnames or [])

    derived_fields = ["surface_area_proxy", "source_permeability_raw"]
    out_fields = fieldnames.copy()
    for df in derived_fields:
        if df not in out_fields:
            out_fields.append(df)

    ks, epsilons, surface_areas = [], [], []
    updated_rows = []

    print(f"Generating NEW Kozeny-Carman labels from {labels_path} -> {output_path}...")

    for row in label_rows:
        img_id = row["image_id"]
        img_path = dataset_dir / img_id
        if not img_path.exists():
            img_path = dataset_dir / Path(img_id).name
        npy_path = dataset_dir.parent / "density" / f"{Path(img_id).stem}.npy"
        if npy_path.exists():
            rho = load_canonical_density(npy_path)
        else:
            spec = DensityPreprocessingSpec(crop_xyxy=(0, 0, args.image_size, args.image_size), image_size=args.image_size)
            rho = load_density_png(img_path, spec)
        k, eps, S = kozeny_carman(rho)

        new_row = dict(row)
        raw_perm = row.get("source_permeability_raw", row.get("permeability", ""))
        new_row["source_permeability_raw"] = raw_perm
        new_row["permeability"] = f"{k:.8g}"
        new_row["surface_area_proxy"] = f"{S:.6f}"

        updated_rows.append(new_row)
        ks.append(k)
        epsilons.append(eps)
        surface_areas.append(S)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_fields)
        writer.writeheader()
        writer.writerows(updated_rows)

    mean_k, std_k = st.mean(ks), st.pstdev(ks)
    print(f"[OK] Successfully wrote KC labels file to: {output_path}")
    print("\n--- Kozeny-Carman Permeability Statistics ---")
    print(f"Permeability KC : Mean = {mean_k:.4f} | Min = {min(ks):.4f} | Max = {max(ks):.4f} | Std = {std_k:.4f}")
    print(f"Porosity eps    : Mean = {st.mean(epsilons):.4f} | Min = {min(epsilons):.4f} | Max = {max(epsilons):.4f}")
    print(f"Surface Area S  : Mean = {st.mean(surface_areas):.4f} | Min = {min(surface_areas):.4f} | Max = {max(surface_areas):.4f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
