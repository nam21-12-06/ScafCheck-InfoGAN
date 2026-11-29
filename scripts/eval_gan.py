"""Evaluates a trained scaffold GAN checkpoint."""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import sys
import yaml
from pathlib import Path

import numpy as np
import torch
import torchvision.utils as vutils
import hashlib

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.models.q_network import QNetwork
from src.data.dataset import build_dataloader
from src.losses.physics import connectivity_loss, pore_loss, smoothness_loss
from src.losses.alignment import porosity_target_from_code
from src.utils.geometry_evaluation import evaluate_geometry_alignment
from src.utils.metrics import (
    compute_mig,
    directional_percolation_rate,
    diversity_ratio,
    intra_batch_ssim,
    opening_feature_statistics,
    validity_rate,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate PI-InfoGAN Generator Checkpoint")
    parser.add_argument("--config", type=str, default="configs/b0_baseline.yaml", help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to model checkpoint .pth file")
    parser.add_argument("--n_samples", type=int, default=256, help="Number of generated samples to evaluate")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument(
        "--anchor_frac",
        type=float,
        default=0.25,
        help="Boundary anchor fraction for directional percolation (default: 0.25; anchor_frac=0 checks actual edges)",
    )
    parser.add_argument("--run_name", type=str, default=None, help="Checkpoint/output folder name used for training")
    parser.add_argument("--alignment_inputs", type=int, default=8, help="Fixed backgrounds for geometry sweeps")
    parser.add_argument("--alignment_steps", type=int, default=11, help="Code levels per geometry sweep")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing evaluation outputs")
    return parser.parse_args()


def calculate_unique_topology_ratio(rhos: torch.Tensor, iou_threshold: float = 0.92) -> float:

    N = rhos.size(0)
    if N <= 1:
        return 100.0

    bin_imgs = (rhos > 0.5).float()

    flattened = bin_imgs.view(N, -1)
    intersection = torch.mm(flattened, flattened.t())
    sum_pixels = flattened.sum(dim=1, keepdim=True)
    union = sum_pixels + sum_pixels.t() - intersection
    iou_matrix = intersection / (union + 1e-8)


    adjacency = (iou_matrix >= iou_threshold).cpu().numpy()
    empty = (sum_pixels[:, 0] == 0).cpu().numpy()
    adjacency |= empty[:, None] & empty[None, :]
    seen = set()
    groups = 0
    for i in range(N):
        if i in seen:
            continue
        groups += 1
        pending = [i]
        seen.add(i)
        while pending:
            node = pending.pop()
            for neighbor in np.flatnonzero(adjacency[node]):
                if int(neighbor) not in seen:
                    seen.add(int(neighbor))
                    pending.append(int(neighbor))
    return 100.0 * groups / N


def evaluation_config_metadata(checkpoint, config, io_config):
    training_config = deepcopy(checkpoint.get("config"))
    evaluation_config = deepcopy(config)
    evaluation_config["io"] = deepcopy(io_config)
    training_weights = checkpoint.get("per_dim_weights")
    if training_weights is None and training_config is not None:
        training_weights = training_config.get("loss", {}).get("per_dim_weights")
    return {
        "training_config": training_config,
        "training_seed": checkpoint.get("seed"),
        "training_per_dim_weights": training_weights,
        "evaluation_config": evaluation_config,
    }


def porosity_target_metrics(rho, codes, loss_config):
    target = porosity_target_from_code(
        codes, code_idx=int(loss_config.get("align_code_idx", 0)),
        p_min=float(loss_config.get("align_p_min", 0.40)),
        p_max=float(loss_config.get("align_p_max", 0.70)),
    ).double()
    actual = 1 - rho.double().mean(dim=(1, 2, 3))
    if actual.shape != target.shape:
        raise ValueError("Alignment evaluation batch sizes must match")
    error = actual - target
    denominator = ((target - target.mean()) ** 2).sum()
    return {
        "mae": float(error.abs().mean()), "rmse": float(error.square().mean().sqrt()),
        "r2": float(1 - error.square().sum() / denominator) if denominator > 1e-12 else None,
        "actual_mean": float(actual.mean()), "target_mean": float(target.mean()),
    }


@torch.no_grad()
def porosity_cross_effects(generator, loss_config, seed, n_inputs=8, n_steps=11):

    device = next(generator.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    z = torch.randn(n_inputs, generator.z_dim, generator=rng, device=device)
    base = torch.rand(n_inputs, generator.c_cont, generator=rng, device=device) * 2 - 1
    cat = torch.arange(n_inputs, device=device) % generator.c_cat
    one_hot = torch.nn.functional.one_hot(cat, generator.c_cat).float()
    aligned_idx = int(loss_config.get("align_code_idx", 0))
    result = {}
    for dim in range(generator.c_cont):
        if dim == aligned_idx:
            continue
        trajectories = []
        for value in torch.linspace(-1, 1, n_steps, device=device):
            codes = base.clone()
            codes[:, dim] = value
            rho = (generator(z, one_hot, codes) + 1) / 2
            trajectories.append(1 - rho.mean((1, 2, 3)))
        values = torch.stack(trajectories)
        ranges = values.max(0).values - values.min(0).values
        result[f"c{dim+1}"] = {"porosity_range_mean": float(ranges.mean()),
                                "porosity_range_max": float(ranges.max())}
    return {"n_inputs": n_inputs, "n_steps": n_steps, "seed": seed,
            "background": "fixed random codes per input; categories cycle",
            "off_target_sweeps": result}


def evaluate_gan(args=None):
    if args is None:
        args = parse_args()

    if args.n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if getattr(args, "alignment_inputs", 8) < 1 or getattr(args, "alignment_steps", 11) < 2:
        raise ValueError("Require alignment_inputs>=1 and alignment_steps>=2")


    config_path = ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(config_path)

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    dcfg = cfg.get("data", {})
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", cfg.get("training", {}))
    iocfg = cfg.get("io", {})

    profile_name = cfg.get("recovery", {}).get("profile", config_path.stem)
    run_name = getattr(args, "run_name", None)
    if run_name:
        if not run_name.replace("_", "").replace("-", "").isalnum():
            raise ValueError("run_name must contain only letters, digits, underscores or hyphens")
        profile_name = run_name
        iocfg = {**iocfg, "ckpt_dir": f"checkpoints/{run_name}",
                 "output_dir": f"outputs/{run_name}"}
    seed = int(iocfg.get("seed", dcfg.get("seed", 42)))
    out_dir = ROOT / iocfg.get("output_dir", f"outputs/{profile_name}")
    if not getattr(args, "overwrite", False):
        for name in ("eval_samples.png", "eval_scorecard.json"):
            if (out_dir / name).exists():
                raise FileExistsError(f"Existing evaluation: {out_dir / name}. Use --overwrite explicitly.")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


    if args.device:
        device = torch.device(args.device)
    else:
        cfg_dev = tcfg.get("device", "auto")
        if cfg_dev == "auto":
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            device = torch.device(cfg_dev if torch.cuda.is_available() or cfg_dev == "cpu" else "cpu")


    ckpt_dir = ROOT / iocfg.get("ckpt_dir", f"checkpoints/{profile_name}")
    if args.checkpoint:
        ckpt_path = ROOT / args.checkpoint if not Path(args.checkpoint).is_absolute() else Path(args.checkpoint)
    else:
        ckpt_path = ckpt_dir / f"{profile_name}_final.pth"
        if not ckpt_path.exists() and not run_name:
            ckpt_path = ROOT / "checkpoints" / "generator_final.pth"

    if not ckpt_path.exists():
        print(f"[ERROR] Checkpoint file not found: {ckpt_path}")
        return

    print(f"\n[INFO] Evaluating PI-InfoGAN [{profile_name}] checkpoint: {ckpt_path}")
    print(f"[INFO] Target Device: {device} | Evaluation Samples: {args.n_samples}")

    image_size = dcfg.get("image_size", 256)
    z_dim = mcfg.get("z_dim", 64)
    c_cat = mcfg.get("c_cat", 3)
    c_cont = mcfg.get("c_cont", 3)
    g_base_ch = mcfg.get("g_base_ch", 64)
    d_base_ch = mcfg.get("d_base_ch", 64)
    d_n_layers = mcfg.get("d_n_layers", 4)
    q_hidden_ch = mcfg.get("q_hidden_ch", 128)


    G = Generator(
        z_dim=z_dim,
        c_cat=c_cat,
        c_cont=c_cont,
        image_size=image_size,
        base_ch=g_base_ch,
    ).to(device)

    D = Discriminator(
        in_channels=1,
        base_ch=d_base_ch,
        n_layers=d_n_layers,
        use_spectral_norm=mcfg.get("use_spectral_norm", True),
        minibatch_stddev=mcfg.get("minibatch_stddev", True),
    ).to(device)

    dummy_x = torch.zeros(1, 1, image_size, image_size, device=device)
    with torch.no_grad():
        _, dummy_feat = D(dummy_x)
    d_feat_ch = dummy_feat.size(1)

    Q = QNetwork(
        in_features=d_feat_ch,
        c_cat=c_cat,
        c_cont=c_cont,
        hidden_ch=q_hidden_ch,
    ).to(device)


    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    for name, model in (("G", G), ("D", D), ("Q", Q)):
        state = next((ckpt[key] for key in (f"{name.lower()}_state_dict", f"{name}_state_dict", name) if key in ckpt), None)
        if not isinstance(state, dict):
            raise ValueError(f"Checkpoint is missing {name} weights")
        model.load_state_dict(state, strict=True)

    G.eval()
    D.eval()
    Q.eval()


    csv_path = str(ROOT / dcfg.get("csv_path", "data/canonical_dataset/labels_kc.csv"))
    image_dir = str(ROOT / dcfg.get("image_dir", "data/canonical_dataset/images"))

    real_loader = build_dataloader(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=image_size,
        batch_size=min(args.n_samples, 64),
        split="all",
        split_manifest=str(ROOT / dcfg["split_manifest"]) if dcfg.get("split_manifest") else None,
        augment=False,
    )

    real_imgs_list = []
    for batch in real_loader:
        real_imgs_list.append(batch["image"])
    real_imgs = torch.cat(real_imgs_list, dim=0).to(device)
    real_rho = (real_imgs + 1.0) / 2.0


    n_samples = args.n_samples
    batch_size = 32
    n_batches = int(np.ceil(n_samples / batch_size))

    fake_rhos_list = []
    cat_true_list = []
    cat_pred_list = []
    cont_true_list = []
    cont_pred_list = []

    conn_losses_list = []
    pore_losses_list = []
    smooth_losses_list = []
    batch_sizes = []

    print("[INFO] Generating fake scaffold samples and querying Q-Network...")
    with torch.no_grad():
        for _ in range(n_batches):
            cur_bs = min(batch_size, n_samples - len(fake_rhos_list) * batch_size)
            if cur_bs <= 0:
                break
            z, cat_idx, cat_oh, cont = G.sample_codes(cur_bs, device)
            fake_imgs = G(z, cat_oh, cont)
            rho = (fake_imgs + 1.0) / 2.0
            fake_rhos_list.append(rho.cpu())


            _, feat = D(fake_imgs)
            cat_logits, cont_mu, _ = Q(feat)

            if cat_logits is not None:
                cat_true_list.append(cat_idx.cpu().numpy())
                cat_pred_list.append(cat_logits.argmax(dim=1).cpu().numpy())

            if cont_mu is not None:
                cont_true_list.append(cont.cpu().numpy())
                cont_pred_list.append(cont_mu.cpu().numpy())


            loss_c = float(connectivity_loss(rho).item())
            loss_p = float(pore_loss(rho).item())
            loss_s = float(smoothness_loss(rho).item())
            batch_sizes.append(cur_bs)
            conn_losses_list.append(loss_c)
            pore_losses_list.append(loss_p)
            smooth_losses_list.append(loss_s)

    fake_rhos = torch.cat(fake_rhos_list, dim=0)


    print("[INFO] Computing discrete morphological validity & directional percolation...")
    val_rate, val_details = validity_rate(
        fake_rhos,
        threshold=0.5,
        largest_cc_frac_min=0.75,
        min_strut_px=2,
        solid_frac_min=0.05,
        solid_frac_max=0.95,
    )
    perc_rate, perc_details = directional_percolation_rate(
        fake_rhos,
        threshold=0.5,
        anchor_frac=args.anchor_frac,
    )
    opening = opening_feature_statistics(fake_rhos, threshold=0.5, size_px=2)
    opening_means = {
        key: float(np.mean([v for v in values if v is not None]))
        if any(v is not None for v in values) else None
        for key, values in opening.items()
    }
    full_valid_mask = np.array(val_details["is_valid"])


    solid_fracs = np.array(val_details["solid_frac"])
    mean_solid_frac = float(np.mean(solid_fracs))
    min_solid_frac = float(np.min(solid_fracs))
    max_solid_frac = float(np.max(solid_fracs))
    valid_range_pct = float(np.mean((solid_fracs >= 0.05) & (solid_fracs <= 0.95)) * 100.0)


    print("[INFO] Computing diversity metrics and intra-batch SSIM...")
    intra_ssim = intra_batch_ssim(fake_rhos, max_pairs=256, seed=seed)
    div_ratio = diversity_ratio(real_rho, fake_rhos)
    unique_topology_all = calculate_unique_topology_ratio(fake_rhos)


    if int(full_valid_mask.sum()) > 0:
        unique_topology_valid = calculate_unique_topology_ratio(fake_rhos[full_valid_mask])
    else:
        unique_topology_valid = None


    print("[INFO] Computing InfoGAN code recovery and Q-MIG with shuffle baseline...")
    cat_true = np.concatenate(cat_true_list, axis=0) if cat_true_list else np.array([])
    cat_pred = np.concatenate(cat_pred_list, axis=0) if cat_pred_list else np.array([])
    cont_true = np.concatenate(cont_true_list, axis=0) if cont_true_list else np.zeros((n_samples, 0))
    cont_pred = np.concatenate(cont_pred_list, axis=0) if cont_pred_list else np.zeros((n_samples, 0))

    cat_acc = float(np.mean(cat_pred == cat_true) * 100.0) if len(cat_true) else 0.0
    cont_mae = float(np.mean(np.abs(cont_pred - cont_true))) if cont_true.shape[1] else 0.0


    r2_dims = []
    if cont_true.shape[1]:
        for j in range(cont_true.shape[1]):
            den = float(((cont_true[:, j] - cont_true[:, j].mean()) ** 2).sum())
            num = float(((cont_true[:, j] - cont_pred[:, j]) ** 2).sum())
            r2_dims.append(float(1.0 - num / den) if den > 1e-12 else float("nan"))
    avg_cont_r2 = float(np.nanmean(r2_dims)) if r2_dims else 0.0


    if len(cat_true) and cont_true.shape[1]:
        all_factors = np.concatenate([cat_true[:, None].astype(float), cont_true], axis=1)
        all_codes = np.concatenate([cat_pred[:, None].astype(float), cont_pred], axis=1)
    elif cont_true.shape[1]:
        all_factors = cont_true
        all_codes = cont_pred
    else:
        all_factors = np.zeros((n_samples, 0))
        all_codes = np.zeros((n_samples, 0))

    q_mig_score, q_mig_shuffle_baseline, _ = compute_mig(all_codes, all_factors, n_bins=20, shuffle_seed=seed)
    q_mig_net = max(0.0, q_mig_score - q_mig_shuffle_baseline)

    alignment_evaluation = None
    geometry_evaluation = None
    training_loss = (ckpt.get("config") or {}).get("loss", {})
    if float(training_loss.get("property_align", 0.0)) > 0:
        print("[INFO] Evaluating geometry alignment and controlled cross-effects...")
        geometry_evaluation = evaluate_geometry_alignment(
            G, fake_rhos, cont_true, training_loss, seed=seed,
            n_inputs=getattr(args, "alignment_inputs", 8),
            n_steps=getattr(args, "alignment_steps", 11),
        )
    if float(training_loss.get("align_porosity", 0.0)) > 0:
        alignment_evaluation = {
            "property": "density porosity", "config_source": "checkpoint",
            "code_idx": int(training_loss.get("align_code_idx", 0)),
            "target_tracking": porosity_target_metrics(fake_rhos, torch.from_numpy(cont_true), training_loss),
            "cross_effects": porosity_cross_effects(G, training_loss, seed),
        }


    avg_conn_loss = float(np.average(conn_losses_list, weights=batch_sizes))
    avg_pore_loss = float(np.average(pore_losses_list, weights=batch_sizes))
    avg_smooth_loss = float(np.average(smooth_losses_list, weights=batch_sizes))


    print("\n" + "=" * 84)
    print(f"               PI-INFOGAN STANDARDIZED EVALUATION SCORECARD [{profile_name}]")
    print("=" * 84)
    print("1. GENERATIVE DIVERSITY & MODE COLLAPSE GUARD:")
    print(f"   - Feature Diversity Ratio (Fake / Real)   : {div_ratio:.4f}  (Structural feature spread only)")
    print(f"   - Local-window SSIM             : {intra_ssim:.4f}  (256 random pairs at most)")
    print(f"   - IoU similarity-group ratio (All samples)     : {unique_topology_all:.2f}%  (IoU threshold: 0.92)")
    print("   - IoU similarity-group ratio (Morphology-passing): " + (f"{unique_topology_valid:.2f}%" if unique_topology_valid is not None else "N/A (no passing samples)"))
    print(f"   - Mean Solid Fraction (Mean Porosity)     : {mean_solid_frac:.4f} ({1.0 - mean_solid_frac:.2%})")
    print(f"   - Solid Fraction Range                    : [{min_solid_frac:.4f}, {max_solid_frac:.4f}]")
    print(f"   - Non-Degenerate Rate (Solid in [0.05, 0.95]): {valid_range_pct:.2f}%  (Target: 100.0%)")
    print("-" * 84)
    print("2. BINARY MORPHOLOGY AND ANCHOR-BAND CONNECTION CHECKS:")
    print(f"   - Morphological Validity Rate (Hard check): {val_rate * 100.0:.2f}%  (Solid fraction in [0.05,0.95], largest CC >= 75%)")
    print(f"   - Directional Percolation Rate (Both axes): {perc_rate * 100.0:.2f}%  (anchor_frac={args.anchor_frac})")
    print(f"     * Solid top-to-bottom anchor-band connection     : {perc_details['solid_rate'] * 100.0:.2f}%")
    print(f"     * Pore left-to-right anchor-band connection   : {perc_details['pore_rate'] * 100.0:.2f}%")
    for phase in ("solid", "pore"):
        removed = opening_means[f"{phase}_removed_fraction"]
        text = f"{removed * 100:.4f}%" if removed is not None else "N/A (phase absent)"
        print(f"   - Mean {phase} fraction removed by 2x2 opening: {text}")
    print("-" * 84)
    print("3. DIFFERENTIABLE PHYSICS LOSSES (CONTINUOUS OPTIMIZATION DIAGNOSTIC):")
    print(f"   - Avg Connectivity Loss (Solid phase)     : {avg_conn_loss:.4f}  (Lower is better)")
    print(f"   - Avg Pore Interconnectivity Loss (Void)  : {avg_pore_loss:.4f}  (Lower is better)")
    print(f"   - Avg Channel Smoothness Loss             : {avg_smooth_loss:.4f}  (Lower is better)")
    print("-" * 84)
    print("4. INFOGAN DISENTANGLEMENT & CODE RECOVERY:")
    print(f"   - Q-head Mutual Information Gap (Q-MIG)   : {q_mig_score:.4f}  (Includes c_cat + c_cont)")
    print(f"   - Q-MIG Shuffle Permutation Baseline      : {q_mig_shuffle_baseline:.4f}  (Finite sample bias control)")
    print(f"   - Q-MIG minus shuffle diagnostic        : {q_mig_net:.4f}  (Clipped at zero)")
    print(f"   - Categorical Code (c_cat) Accuracy       : {cat_acc:.2f}%")
    print(f"   - Continuous Code (c_cont) Mean MAE       : {cont_mae:.4f}")
    print(f"   - Continuous Code (c_cont) Mean R2 Score  : {avg_cont_r2:.4f}  (See each dimension below)")
    for dim_idx, r2_val in enumerate(r2_dims):
        print(f"     * Dimension c{dim_idx + 1} R2 Score            : {r2_val:.4f}")
    if alignment_evaluation is not None:
        tracking = alignment_evaluation["target_tracking"]
        print("5. DENSITY POROSITY ALIGNMENT (TARGETS FROM CHECKPOINT):")
        print(f"   MAE={tracking['mae']:.6f}, RMSE={tracking['rmse']:.6f}, R2={tracking['r2']}")
        for code, effect in alignment_evaluation["cross_effects"]["off_target_sweeps"].items():
            print(f"   {code} off-target porosity range: mean={effect['porosity_range_mean']:.6f}, max={effect['porosity_range_max']:.6f}")
    if geometry_evaluation is not None:
        print("5. GEOMETRY ALIGNMENT (CHECKPOINT SEMANTICS; CONTROLLED SWEEPS):")
        for code, prop in geometry_evaluation["semantics"].items():
            metrics = geometry_evaluation["controlled_sweeps"]["sweeps"][code]["metrics"][prop]
            print(f"   {code} -> {prop}: Spearman={metrics['spearman_mean']}, delta={metrics['endpoint_change_mean']:.6f}, active={metrics['active_fraction']:.2%}")
        hard = geometry_evaluation["controlled_sweeps"]["sweeps"]["c3"]["metrics"]["solid_connectivity_hard_span"]
        print(f"   c3 hard solid span rate: {hard['start_mean']:.2%} -> {hard['end_mean']:.2%}")
        print("   Cross-effects and full trajectories are saved in geometry_alignment in the scorecard.")
        print("   Proxies do not establish physical sizes or independent control; soft connectivity may bridge narrow gaps.")
    print("=" * 84 + "\n")


    out_dir = ROOT / iocfg.get("output_dir", f"outputs/{profile_name}")
    out_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        eval_samples = fake_rhos[:16] * 2.0 - 1.0
        eval_grid = vutils.make_grid(eval_samples, nrow=4, normalize=True, value_range=(-1, 1))
        sample_img_path = out_dir / "eval_samples.png"
        vutils.save_image(eval_grid, sample_img_path)
        print(f"[INFO] Visual sample grid saved to: {sample_img_path}")

    with ckpt_path.open("rb") as checkpoint_file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
        checkpoint_hash = digest.hexdigest()

    scorecard = {
        "profile": profile_name,
        "checkpoint": str(ckpt_path),
        "n_samples": n_samples,
        "evaluation_version": 10,
        "geometry_alignment": geometry_evaluation,
        "porosity_alignment": alignment_evaluation,
        "seed": seed,
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_sha256": checkpoint_hash,
        **evaluation_config_metadata(ckpt, cfg, iocfg),
        "evaluation_config_path": str(config_path),
        "evaluation_arguments": {
            "run_name": run_name, "checkpoint": str(ckpt_path),
            "n_samples": n_samples, "device": str(device),
            "anchor_fraction": args.anchor_frac,
        },
        "device": str(device),
        "n_real_samples": int(real_rho.size(0)),
        "metric_protocol": {
            "threshold": 0.5, "largest_cc_fraction_min": 0.75,
            "opening_square_size_px": 2, "anchor_fraction": args.anchor_frac,
            "opening_rule": "report removed phase fraction; no pass/fail threshold",
            "morphology_rule": "solid fraction range and largest connected component only",
            "spanning_rule": "separate axis diagnostics, not a combined physical validity test",
            "ssim": "local 7x7 uniform windows; sample covariance (49/48); random pairs without replacement; data_range=1",
            "ssim_pairs": min(256, n_samples * (n_samples - 1) // 2),
            "iou_threshold": 0.92, "iou_resolution": image_size,
            "unique_topology": "connected components of IoU similarity graph; transitive groups, not topological equivalence",
            "q_mig": "sampled code recovery; MI and entropy in nats; 20 bins",
            "real_reference": "full dataset, not held-out",
        },

        "diversity_ratio": div_ratio,
        "intra_batch_ssim": intra_ssim,
        "unique_topology_all": unique_topology_all,
        "unique_topology_valid": unique_topology_valid,
        "mean_solid_fraction": mean_solid_frac,
        "mean_porosity": 1.0 - mean_solid_frac,
        "solid_fraction_range": [min_solid_frac, max_solid_frac],
        "non_degenerate_rate": valid_range_pct,

        "morphological_validity_rate": float(val_rate * 100.0),
        "directional_percolation_rate": float(perc_rate * 100.0),
        "solid_load_span_rate": float(perc_details["solid_rate"] * 100.0),
        "pore_fluid_span_rate": float(perc_details["pore_rate"] * 100.0),
        "opening_removed_fraction_mean": opening_means,
        "n_morphology_passing": int(full_valid_mask.sum()),

        "avg_connectivity_loss": avg_conn_loss,
        "avg_pore_loss": avg_pore_loss,
        "avg_smoothness_loss": avg_smooth_loss,

        "q_mig_score": q_mig_score,
        "q_mig_shuffle_baseline": q_mig_shuffle_baseline,
        "q_mig_net": q_mig_net,
        "cat_recovery_accuracy": cat_acc,
        "cont_recovery_mae": cont_mae,
        "cont_recovery_r2": avg_cont_r2,
        "cont_recovery_r2_dims": r2_dims,
    }

    json_path = out_dir / "eval_scorecard.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(scorecard, f, indent=2)
    print(f"[INFO] Standardized scorecard JSON saved to: {json_path}\n")


if __name__ == "__main__":
    evaluate_gan()
