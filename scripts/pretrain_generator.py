"""Pretrains the generator on synthetic topology fields."""

import sys
import yaml
from pathlib import Path
import torch
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.data.topology_pretrain import build_pretrain_dataloader
from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.losses.gan_loss import hinge_d_loss, hinge_g_loss

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Pre-training Generator on {device}...")

    with open("configs/default.yaml", "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    m = cfg["model"]
    size = cfg["data"]["image_size"]

    seed = int(cfg.get("data", {}).get("seed", 42))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    pcfg = cfg.get("pretrain", {})
    iters = pcfg.get("n_iters", 5000)
    batch_size = pcfg.get("batch_size", 16)
    lr = float(pcfg.get("lr", 2e-4))
    n_synthetic = pcfg.get("n_synthetic", 2000)

    G = Generator(
        z_dim=m["z_dim"],
        c_cat=m["c_cat"],
        c_cont=m["c_cont"],
        image_size=size,
        base_ch=m["g_base_ch"]
    ).to(device)

    D = Discriminator(
        in_channels=1,
        base_ch=m.get("d_base_ch", 64),
        n_layers=m.get("d_n_layers", 4),
        use_spectral_norm=True
    ).to(device)

    opt_g = torch.optim.Adam(G.parameters(), lr=lr, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr, betas=(0.5, 0.999))

    loader = build_pretrain_dataloader(n_samples=n_synthetic, image_size=size, batch_size=batch_size, seed=seed)
    data_iter = iter(loader)

    pbar = tqdm(range(1, iters + 1), desc="Pre-training Generator")
    for step in pbar:
        try:
            real = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            real = next(data_iter)

        real = real.to(device)
        bs = real.size(0)


        opt_d.zero_grad(set_to_none=True)
        z, _, cat_oh, cont = G.sample_codes(bs, device)
        with torch.no_grad():
            fake = G(z, cat_oh, cont)

        d_real, _ = D(real)
        d_fake, _ = D(fake.detach())
        loss_d = hinge_d_loss(d_real, d_fake)
        loss_d.backward()
        opt_d.step()


        opt_g.zero_grad(set_to_none=True)
        z, _, cat_oh, cont = G.sample_codes(bs, device)
        fake = G(z, cat_oh, cont)

        d_fake, _ = D(fake)
        loss_g = hinge_g_loss(d_fake)
        loss_g.backward()
        opt_g.step()

        if step % 10 == 0 or step == iters:
            pbar.set_postfix({
                "Loss_D": f"{loss_d.item():.4f}",
                "Loss_G": f"{loss_g.item():.4f}"
            })


    out = Path("checkpoints/pretrain_generator.pt")
    out.parent.mkdir(parents=True, exist_ok=True)


    torch.save({
        "G": G.state_dict(),
        "cfg": cfg,
        "iters": iters,
        "phase_contract": "rho_one_solid_rho_zero_void",
        "data_provenance": "procedural_synthetic_topology_fields_not_public_simp_dataset",
    }, out)
    print(f"Pre-training complete! Saved weights dictionary to {out}")


    G.eval()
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
                ssim_vals.append(float((((2*ma*mb+c1)*(2*cov+c2))/((ma*ma+mb*mb+c1)*(va+vb+c2))).item()))
        intra_ssim = sum(ssim_vals) / len(ssim_vals) if ssim_vals else 1.0

    print("\n--- Pretrain Model Quality Summary ---")
    print(f"1. Final Loss D: {loss_d.item():.4f} (Normal range for pretrain: 1.0 - 1.8)")
    print(f"2. Final Loss G: {loss_g.item():.4f} (Normal range for pretrain: -0.5 - 0.5)")
    print(f"3. Density Binarity (|rho| > 0.8): {binarity:.2f}% (Continuous soft edges during pretrain; binarized in main GAN)")
    print(f"4. Mean Volume Fraction (rho): {mean_density:.4f} (Target scaffold range: 0.35 - 0.65)")
    print(f"5. Intra-batch SSIM: {intra_ssim:.4f} (Mode Collapse Guard Target: < 0.90; Pass: {intra_ssim < 0.90})")

    try:
        from torchvision.utils import save_image
        samples_dir = Path("outputs/pretrain_samples")
        samples_dir.mkdir(parents=True, exist_ok=True)
        sample_path = samples_dir / "pretrain_eval_samples.png"

        save_image((eval_samples + 1.0) / 2.0, sample_path, nrow=4)
        print(f"5. Saved 4x4 evaluation sample grid to {sample_path}")
    except ImportError:
        print("Note: torchvision not installed; skipped saving visual sample image.")


if __name__ == "__main__":
    main()
