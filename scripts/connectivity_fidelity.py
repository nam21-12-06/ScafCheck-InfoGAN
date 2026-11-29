"""Compares soft connectivity penalties with hard geometry labels."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage, stats

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.losses.physics import connectivity_loss, directional_connectivity_loss

EIGHT = np.ones((3, 3), dtype=bool)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--image_dir", default="data/canonical_dataset/images")
    p.add_argument("--output_dir", default="outputs/connectivity_fidelity")
    p.add_argument("--timing_batch", type=int, default=8)
    p.add_argument("--timing_repeats", type=int, default=5)
    return p.parse_args(argv)


def load_images(image_dir: Path) -> tuple[list[str], torch.Tensor]:
    paths = sorted(image_dir.glob("*.png"))
    arr = np.stack([np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255.0 for p in paths])
    return [p.stem for p in paths], torch.from_numpy(arr)[:, None]


def hard_disconnected_fraction(rho: np.ndarray) -> float:
    solid = rho > 0.5
    labels, n = ndimage.label(solid, structure=EIGHT)
    if n == 0:
        return 1.0
    sizes = np.bincount(labels.ravel())[1:]
    return float(1.0 - sizes.max() / solid.sum())


def hard_axis0_spans(rho: np.ndarray) -> bool:
    labels, _ = ndimage.label(rho > 0.5, structure=EIGHT)
    top, bottom = set(labels[0][labels[0] > 0]), set(labels[-1][labels[-1] > 0])
    return bool(top & bottom)


def per_image(fn, images: torch.Tensor, **kw) -> np.ndarray:
    return np.array([float(fn(images[i:i + 1], **kw)) for i in range(images.size(0))])


def synthetic_cases(size: int = 256) -> dict:
    strut = torch.zeros(1, 1, size, size)
    strut[..., :, size // 2 - 4: size // 2 + 4] = 1.0
    gap = strut.clone()
    gap[..., size // 2, :] = 0.0
    out = {}
    for name, img in (("intact_vertical_strut", strut), ("strut_with_1px_cut", gap)):
        out[name] = {
            "hard_spans_axis0": hard_axis0_spans(img[0, 0].numpy()),
            **{f"directional_{m}": float(directional_connectivity_loss(img, axis=0, mode=m))
               for m in ("legacy", "strict")},
        }
    return out


def timing(images: torch.Tensor, batch: int, repeats: int) -> dict:
    x = images[:batch].clone()
    losses = {"connectivity": lambda r, m: connectivity_loss(r, mode=m),
              "directional": lambda r, m: directional_connectivity_loss(r, axis=0, mode=m)}
    out = {}
    for name, fn in losses.items():
        for mode in ("legacy", "strict"):
            times = []
            for _ in range(repeats + 1):
                rho = x.clone().requires_grad_(True)
                t0 = time.perf_counter()
                fn(rho, mode).backward()
                times.append(time.perf_counter() - t0)
            out[f"{name}_{mode}"] = float(np.median(times[1:]))
    return {"device": "cpu", "batch": batch, "resolution": int(images.size(-1)),
            "median_seconds_fwd_bwd": out, "torch_threads": torch.get_num_threads()}


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(0)
    names, images = load_images(ROOT / args.image_dir)
    hard = np.array([hard_disconnected_fraction(images[i, 0].numpy()) for i in range(len(names))])
    spans = np.array([hard_axis0_spans(images[i, 0].numpy()) for i in range(len(names))])

    report = {"n_images": len(names), "resolution": int(images.size(-1)),
              "hard_disconnected_fraction_mean": float(hard.mean()),
              "hard_solid_spans_axis0_rate": float(spans.mean()), "modes": {}}
    for mode in ("legacy", "strict"):
        conn = per_image(connectivity_loss, images, mode=mode)
        direc = per_image(directional_connectivity_loss, images, axis=0, mode=mode)
        report["modes"][mode] = {
            "connectivity_loss_mean": float(conn.mean()),
            "connectivity_pearson_vs_hard": float(stats.pearsonr(conn, hard).statistic),
            "connectivity_spearman_vs_hard": float(stats.spearmanr(conn, hard).statistic),
            "connectivity_mae_vs_hard": float(np.abs(conn - hard).mean()),
            "directional_loss_mean": float(direc.mean()),
        }
    report["synthetic"] = synthetic_cases(int(images.size(-1)))
    report["timing"] = timing(images, args.timing_batch, args.timing_repeats)

    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
