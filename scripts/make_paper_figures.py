"""Generates manuscript figures from saved evaluations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_with_ci import load_models

RUNS = {"b0_baseline": ("B0", "configs/b0_baseline.yaml"),
        "c2_recovery_w141": (r"B0 + $w_{c_2}{=}4$", "configs/b0_baseline.yaml"),
        "exp_align_c1_porosity": ("B0 + porosity align.", "configs/exp_align_c1_porosity.yaml")}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output_dir", default="paper/figures")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n_steps", type=int, default=7)
    return p.parse_args(argv)


def real_grid(n: int = 16) -> np.ndarray:
    manifest = json.loads((ROOT / "data/canonical_dataset/splits_geometry_v1.json").read_text(encoding="utf-8"))
    first_of_group: dict[str, str] = {}
    for image, group in sorted(manifest["geometry_groups"].items()):
        first_of_group.setdefault(group, image)
    names = [first_of_group[g] for g in sorted(first_of_group)][:n]
    imgs = []
    for name in names:
        stem = Path(name).stem
        imgs.append(np.asarray(Image.open(ROOT / "data/canonical_dataset/images" / f"{stem}.png").convert("L")))
    side = int(np.sqrt(n))
    rows = [np.concatenate(imgs[r * side:(r + 1) * side], axis=1) for r in range(side)]
    return np.concatenate(rows, axis=0)


def samples_figure(out: Path):
    panels = [("Real (one per geometry group)", real_grid())]
    for run, (label, _) in RUNS.items():
        panels.append((label, np.asarray(Image.open(ROOT / "outputs" / run / "eval_ci/test/fake_grid.png").convert("L"))))
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.05))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=7)
        ax.axis("off")
    fig.tight_layout(pad=0.6)
    fig.savefig(out / "samples.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


@torch.no_grad()
def sweep(run: str, code: int, seed: int, n_steps: int):
    _, cfg_path = RUNS[run]
    ckpt = torch.load(ROOT / "checkpoints" / run / f"{run}_final.pth", map_location="cpu", weights_only=False)
    cfg = ckpt.get("config") or yaml.safe_load((ROOT / cfg_path).read_text(encoding="utf-8"))
    G, _, _, _ = load_models(ckpt, cfg, torch.device("cpu"))
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(1, G.z_dim, generator=gen).repeat(n_steps, 1)
    cat = F.one_hot(torch.zeros(n_steps, dtype=torch.long), num_classes=G.c_cat).float()
    cont = torch.zeros(n_steps, G.c_cont)
    values = torch.linspace(-1.0, 1.0, n_steps)
    cont[:, code] = values
    rho = ((G(z, cat, cont) + 1.0) * 0.5).clamp(0.0, 1.0)[:, 0].numpy()
    return values.numpy(), rho


def _traversal_label(run: str, code: int, base: str) -> str:
    metrics_path = ROOT / "outputs" / run / "eval_ci" / "test" / "metrics.json"
    if metrics_path.exists():
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        r2_list = (metrics.get("q_recovery") or {}).get("cont_recovery_r2") or []
        if code < len(r2_list) and r2_list[code] is not None:
            return rf"{base} ($R^2_Q{{=}}{r2_list[code]:.2f}$)"
    return base


def traversal_figure(out: Path, seed: int, n_steps: int):
    rows = [("b0_baseline", 1, _traversal_label("b0_baseline", 1, r"B0, $c_2$")),
            ("b0_baseline", 2, _traversal_label("b0_baseline", 2, r"B0, $c_3$")),
            ("c2_recovery_w141", 2, _traversal_label("c2_recovery_w141", 2, r"B0+$w_{c_2}{=}4$, $c_3$"))]
    fig, axes = plt.subplots(len(rows), n_steps, figsize=(7.0, 3.35))
    for r, (run, code, label) in enumerate(rows):
        values, rho = sweep(run, code, seed, n_steps)
        for c in range(n_steps):
            ax = axes[r, c]
            ax.imshow(rho[c], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(rf"$\phi$={1.0 - rho[c].mean():.2f}", fontsize=6.5, labelpad=1)
            if r == 0:
                ax.set_title(f"{round(float(values[c]), 2) + 0.0:+.2f}", fontsize=7)
            if c == 0:
                ax.set_ylabel(label, fontsize=6.5)
    fig.tight_layout(pad=0.2, h_pad=0.3, w_pad=0.1)
    fig.savefig(out / "traversal.pdf", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main(argv=None):
    args = parse_args(argv)
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    samples_figure(out)
    traversal_figure(out, args.seed, args.n_steps)
    print("wrote samples.pdf, traversal.pdf to", out)


if __name__ == "__main__":
    main()
