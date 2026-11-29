"""Creates geometry-group train, validation, and test splits."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import BoneScaffoldDataset
from src.data.geometry_split import build_geometry_split
from src.utils.training_state import dataset_fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="data/canonical_dataset/labels_kc.csv")
    parser.add_argument("--images", default="data/canonical_dataset/images")
    parser.add_argument("--output", default="data/canonical_dataset/splits_geometry_v1.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mse_threshold", type=float, default=2e-4)
    args = parser.parse_args()
    output = ROOT / args.output
    if output.exists():
        raise FileExistsError(f"Existing manifest: {output}. Choose a new output path.")
    dataset = BoneScaffoldDataset(str(ROOT / args.csv), str(ROOT / args.images),
                                  image_size=256, split="all", augment=False)
    manifest = build_geometry_split([s[1]["image_id"] for s in dataset.samples], dataset._cache,
                                    seed=args.seed, mse_threshold=args.mse_threshold)
    manifest["metadata"]["dataset_sha256"] = dataset_fingerprint(dataset)
    manifest["metadata"]["source_csv"] = args.csv
    manifest["metadata"]["image_size"] = 256
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    print(f"Saved {output}: {manifest['metadata']['n_groups']} groups; "
          + ", ".join(f"{p}={len(manifest[p])}" for p in ("train", "val", "test")))


if __name__ == "__main__":
    main()
