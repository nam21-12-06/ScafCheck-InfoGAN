"""Evaluates the pretrained scaffold generator."""

import sys
import yaml
from pathlib import Path
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models.generator import Generator


def evaluate_checkpoint(ckpt_path: str = "checkpoints/pretrain_generator.pt"):
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        print(f"Error: Checkpoint file '{ckpt_path}' not found!")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating pretrained checkpoint '{ckpt_path}' on {device}...")

    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m = cfg["model"]
    size = cfg["data"]["image_size"]


    G = Generator(
        z_dim=m["z_dim"],
        c_cat=m["c_cat"],
        c_cont=m["c_cont"],
        image_size=size,
        base_ch=m["g_base_ch"]
    ).to(device)


    ck = torch.load(ckpt_file, map_location=device, weights_only=False)
    state = ck.get("G_state_dict", ck.get("g_state_dict", ck.get("G", ck.get("model_state_dict", ck))))
    if isinstance(state, dict):
        model_dict = G.state_dict()
        filtered = {k: v for k, v in state.items() if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(filtered)
        G.load_state_dict(model_dict)
    else:
        G.load_state_dict(state, strict=False)
    G.eval()


    torch.manual_seed(42)
    with torch.no_grad():
        z, _, cat_oh, cont = G.sample_codes(16, device)
        eval_samples = G(z, cat_oh, cont)


        binarity = (eval_samples.abs() > 0.8).float().mean().item() * 100
        mean_density = ((eval_samples + 1.0) / 2.0).mean().item()


        x = eval_samples.detach().float().flatten(1)
        ssim_vals = []
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        for i in range(x.size(0)):
            for j in range(i + 1, x.size(0)):
                a, b = x[i], x[j]
                ma, mb = a.mean(), b.mean()
                va, vb = a.var(unbiased=False), b.var(unbiased=False)
                cov = ((a - ma) * (b - mb)).mean()
                ssim_vals.append(float((((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))).item()))
        intra_ssim = sum(ssim_vals) / len(ssim_vals) if ssim_vals else 1.0

    print("\n==================================================")
    print("      PRETRAIN CHECKPOINT EVALUATION REPORT      ")
    print("==================================================")
    print(f"1. Checkpoint Path       : {ckpt_path}")
    print(f"2. Mean Volume Fraction : {mean_density:.4f} (Target scaffold range: 0.35 - 0.65)")
    print(f"3. Density Binarity     : {binarity:.2f}% (Continuous soft edges; binarized in main GAN)")
    print(f"4. Intra-batch SSIM     : {intra_ssim:.4f} (Mode Collapse Guard Target: < 0.90 | PASS: {intra_ssim < 0.90})")

    try:
        from torchvision.utils import save_image
        samples_dir = Path("outputs/pretrain_samples")
        samples_dir.mkdir(parents=True, exist_ok=True)
        sample_path = samples_dir / "pretrain_eval_samples.png"
        save_image((eval_samples + 1.0) / 2.0, sample_path, nrow=4)
        print(f"5. Visual Grid Output   : Saved 4x4 sample grid to {sample_path}")
    except ImportError:
        print("Note: torchvision not installed; skipped saving visual sample image.")
    print("==================================================\n")


if __name__ == "__main__":
    evaluate_checkpoint()
