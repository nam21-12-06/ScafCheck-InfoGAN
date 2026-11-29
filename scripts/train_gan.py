"""Trains and checkpoints the physics-informed InfoGAN."""

import argparse
import copy
import hashlib
import math
import random
import numpy as np
import sys
import yaml
from pathlib import Path
import torch
import torchvision.utils as vutils
from tqdm import tqdm

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.models.generator import Generator
from src.models.discriminator import Discriminator
from src.models.q_network import QNetwork
from src.models.surrogate import FEMSurrogate
from src.data.dataset import build_dataloader
from src.data.augment import diff_augment
from src.losses.gan_loss import hinge_d_loss, hinge_g_loss
from src.losses.info_loss import info_loss
from src.losses.physics import CONNECTIVITY_MODES, connectivity_loss, pore_loss, strut_loss, smoothness_loss, binarity_loss, fragment_count_loss
from src.losses.alignment import porosity_alignment_loss, property_alignment_loss
from src.utils.training_state import (
    TrainingCSV, capture_rng, alignment_contract,
    validate_alignment_resume, restore_data_iterator,
    make_resume_contract, validate_resume_checkpoint,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train PI-InfoGAN with Physics & Surrogate Supervision")
    parser.add_argument("--config", type=str, default="configs/b0_baseline.yaml", help="Path to YAML config file")
    parser.add_argument("--total_iters", type=int, default=None, help="Override total training iterations")
    parser.add_argument("--batch_size", type=int, default=None, help="Override training batch size")
    parser.add_argument("--device", type=str, default=None, help="Override target device (cuda/cpu)")
    parser.add_argument("--resume", type=str, nargs="?", const="auto", default=None, help="Resume training from checkpoint path or 'auto' for latest checkpoint")
    parser.add_argument("--run_name", type=str, default=None, help="Separate checkpoint/output folder name")
    parser.add_argument("--per_dim_weights", type=float, nargs="+", default=None, help="Override continuous code recovery weights")
    parser.add_argument("--align_porosity", type=float, default=None, help="Override porosity alignment loss weight")
    parser.add_argument("--property_align", type=float, default=None, help="Override three-code geometry ranking weight")
    return parser.parse_args()


def train(args=None):
    if args is None:
        args = parse_args()


    config_path = ROOT / args.config if not Path(args.config).is_absolute() else Path(args.config)
    if not config_path.exists():
        print(f"[WARNING] Config file {config_path} not found. Falling back to configs/default.yaml")
        config_path = ROOT / "configs" / "default.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)


    dcfg = cfg.get("data", {})
    mcfg = cfg.get("model", {})
    tcfg = cfg.get("train", cfg.get("training", {}))
    lcfg = cfg.get("loss", tcfg)
    scfg = cfg.get("surrogate", {})
    iocfg = cfg.get("io", {})

    profile_name = config_path.stem
    run_name = getattr(args, "run_name", None)
    if run_name:
        if not run_name.replace("_", "").replace("-", "").isalnum():
            raise ValueError("run_name must contain only letters, digits, underscores or hyphens")
        profile_name = run_name
        iocfg = {**iocfg, "ckpt_dir": f"checkpoints/{run_name}",
                 "output_dir": f"outputs/{run_name}", "log_dir": f"outputs/{run_name}/logs"}
    resume_arg = getattr(args, "resume", None) or tcfg.get("resume", None)
    if not resume_arg:
        for directory in (iocfg.get("ckpt_dir", f"checkpoints/{profile_name}"),
                          iocfg.get("output_dir", f"outputs/{profile_name}"),
                          iocfg.get("log_dir", f"outputs/{profile_name}/logs")):
            destination = ROOT / directory
            if destination.exists() and any(destination.iterdir()):
                raise FileExistsError(f"Existing results: {destination}. Choose a new --run_name or resume the run.")


    seed = int(iocfg.get("seed", dcfg.get("seed", 42)))
    random.seed(seed)
    np.random.seed(seed)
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

    print(f"[INFO] Initializing PI-InfoGAN [{profile_name}] training on {device} using config [{config_path.name}]...")

    image_size = dcfg.get("image_size", 256)
    batch_size = args.batch_size if args.batch_size is not None else tcfg.get("batch_size", 16)
    total_iters = args.total_iters if args.total_iters is not None else tcfg.get("total_iters", 10000)
    warmup_iters = tcfg.get("warmup_iters", lcfg.get("warmup_iters", 500))

    lr_g = float(tcfg.get("lr_g", 2.0e-4))
    lr_d = float(tcfg.get("lr_d", 2.0e-4))
    beta1 = float(tcfg.get("beta1", 0.5))
    beta2 = float(tcfg.get("beta2", 0.999))
    log_every = tcfg.get("log_every", 200)
    ckpt_every = tcfg.get("ckpt_every", 1000)

    ema_decay = float(tcfg.get("ema_decay", 0.0))
    r1_gamma = float(tcfg.get("r1_gamma", 0.0))
    r1_every = int(tcfg.get("r1_every", 16))
    if not (0.0 <= ema_decay < 1.0) or r1_gamma < 0 or r1_every < 1:
        raise ValueError("Require 0 <= train.ema_decay < 1, train.r1_gamma >= 0 and train.r1_every >= 1")


    lambda_adv = float(lcfg.get("adv", 1.0))
    lambda_info_cat = float(lcfg.get("info_cat", lcfg.get("lambda_info_cat", 3.0)))
    lambda_info_cont = float(lcfg.get("info_cont", lcfg.get("lambda_info_cont", 1.5)))
    lambda_conn = float(lcfg.get("conn", lcfg.get("lambda_conn", 1.0)))
    lambda_pore = float(lcfg.get("pore", lcfg.get("lambda_pore", 1.5)))
    lambda_strut = float(lcfg.get("strut", 0.5))
    lambda_smooth = float(lcfg.get("smooth", 0.1))
    lambda_binary = float(lcfg.get("binary", 0.0))
    lambda_fragments = float(lcfg.get("fragments", 0.0))
    cont_logvar_floor = lcfg.get("cont_logvar_floor")
    if cont_logvar_floor is not None:
        cont_logvar_floor = float(cont_logvar_floor)
    if lambda_binary < 0 or lambda_fragments < 0 or (cont_logvar_floor is not None and not math.isfinite(cont_logvar_floor)):
        raise ValueError("Require nonnegative binary/fragments weights and finite cont_logvar_floor")
    lambda_surr = float(lcfg.get("surr", lcfg.get("lambda_surr", 1.0)))


    connectivity_mode = str(lcfg.get("connectivity_mode", "legacy"))
    if connectivity_mode not in CONNECTIVITY_MODES:
        raise ValueError(f"loss.connectivity_mode must be one of {CONNECTIVITY_MODES}")
    if float(lcfg.get("continuity", 0.0)) > 0:
        print("[WARN] loss.continuity is set but train_gan.py does not apply a continuity term; "
              "it has no effect on training.")


    property_arg = getattr(args, "property_align", None)
    lambda_property = float(property_arg if property_arg is not None else lcfg.get("property_align", 0.0))
    property_start = int(lcfg.get("property_align_start_step", 0))
    property_mode = lcfg.get("property_align_mode", "directional_connectivity")
    property_axis = int(lcfg.get("property_align_directional_axis", 0))
    property_anchor = float(lcfg.get("property_align_anchor_frac", 0.25))
    if not math.isfinite(lambda_property) or lambda_property < 0 or property_start < 0:
        raise ValueError("Require finite nonnegative property_align and nonnegative start step")
    if lambda_property > 0:
        if int(mcfg.get("c_cont", 3)) != 3 or property_mode != "directional_connectivity":
            raise ValueError("Property alignment requires c_cont=3 and directional_connectivity mode")
        if property_axis not in (0, 1) or not 0 < property_anchor <= 0.5:
            raise ValueError("Require property alignment axis 0/1 and anchor fraction in (0,0.5]")
        if lambda_surr > 0:
            raise ValueError("Set surr=0: the legacy surrogate code targets conflict with geometry alignment")
    align_porosity_arg = getattr(args, "align_porosity", None)
    lambda_align_porosity = float(align_porosity_arg if align_porosity_arg is not None else lcfg.get("align_porosity", 0.0))
    align_code_idx = int(lcfg.get("align_code_idx", 0))
    align_p_min = float(lcfg.get("align_p_min", 0.40))
    align_p_max = float(lcfg.get("align_p_max", 0.70))
    if not math.isfinite(lambda_align_porosity) or lambda_align_porosity < 0:
        raise ValueError("align_porosity must be finite and nonnegative")
    if lambda_property > 0 and lambda_align_porosity > 0:
        raise ValueError("Choose property_align or legacy align_porosity, not both")
    if lambda_align_porosity > 0:
        if not 0 <= align_code_idx < int(mcfg.get("c_cont", 3)):
            raise ValueError("align_code_idx is outside the continuous code range")
        if not (math.isfinite(align_p_min) and math.isfinite(align_p_max)
                and 0 <= align_p_min < align_p_max <= 1):
            raise ValueError("Require finite 0 <= align_p_min < align_p_max <= 1")
    lcfg = {**lcfg, "property_align": lambda_property,
            "property_align_start_step": property_start, "property_align_mode": property_mode,
            "property_align_directional_axis": property_axis, "property_align_anchor_frac": property_anchor,
            "align_porosity": lambda_align_porosity,
            "align_code_idx": align_code_idx, "align_p_min": align_p_min, "align_p_max": align_p_max,
            "connectivity_mode": connectivity_mode}
    print(f"[INFO] Connectivity loss mode: {connectivity_mode}")

    if lambda_align_porosity > 0.0:
        print(f"[INFO] Porosity alignment enabled: weight={lambda_align_porosity}, code_idx={align_code_idx}, range=[{align_p_min}, {align_p_max}]")
    if lambda_property > 0:
        print(f"[INFO] Geometry alignment: c1=strut, c2=pore size, c3=solid directional connectivity; weight={lambda_property}")


    z_dim = mcfg.get("z_dim", 64)
    c_cat = mcfg.get("c_cat", 3)
    c_cont = mcfg.get("c_cont", 3)
    g_base_ch = mcfg.get("g_base_ch", 64)
    per_dim_weights = getattr(args, "per_dim_weights", None)
    if per_dim_weights is None:
        per_dim_weights = lcfg.get("per_dim_weights", [1.0] * c_cont)
    if (not isinstance(per_dim_weights, (list, tuple)) or
            len(per_dim_weights) != c_cont):
        raise ValueError(f"loss.per_dim_weights must contain {c_cont} weights")
    per_dim_weights = [float(weight) for weight in per_dim_weights]
    if not all(torch.isfinite(torch.tensor(weight)).item() and weight > 0 for weight in per_dim_weights):
        raise ValueError("loss.per_dim_weights must be finite and positive")
    print(f"[INFO] Continuous code recovery weights: {per_dim_weights}")


    G = Generator(
        z_dim=z_dim,
        c_cat=c_cat,
        c_cont=c_cont,
        image_size=image_size,
        base_ch=g_base_ch
    ).to(device)


    pretrain_cfg_path = cfg.get("pretrain", {}).get("generator_checkpoint", tcfg.get("pretrain_ckpt", "checkpoints/pretrain_generator.pt"))
    pretrain_paths = [
        ROOT / pretrain_cfg_path,
        ROOT / "checkpoints" / "generator_pretrain.pth",
        ROOT / "checkpoints" / "pretrain_generator.pt",
    ]
    pretrain_loaded = False
    for pt_path in pretrain_paths:
        if pt_path.exists():
            print(f"[INFO] Loading pre-trained Generator from: {pt_path}")
            ckpt = torch.load(pt_path, map_location=device, weights_only=False)
            state_dict = ckpt.get("G_state_dict", ckpt.get("g_state_dict", ckpt.get("G", ckpt.get("model_state_dict", ckpt))))
            if isinstance(state_dict, dict):
                model_dict = G.state_dict()
                filtered = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
                model_dict.update(filtered)
                G.load_state_dict(model_dict)
                print(f"[INFO] Successfully loaded {len(filtered)}/{len(model_dict)} layers from pre-trained Generator.")
                pretrain_loaded = True
            else:
                G.load_state_dict(ckpt, strict=False)
                pretrain_loaded = True
            break
    if not pretrain_loaded:
        print("[WARNING] Pre-trained Generator checkpoint not found. Starting G from scratch.")


    d_base_ch = mcfg.get("d_base_ch", 64)
    d_n_layers = mcfg.get("d_n_layers", 4)
    use_spectral_norm = mcfg.get("use_spectral_norm", True)
    minibatch_stddev = mcfg.get("minibatch_stddev", True)

    D = Discriminator(
        in_channels=1,
        base_ch=d_base_ch,
        n_layers=d_n_layers,
        use_spectral_norm=use_spectral_norm,
        minibatch_stddev=minibatch_stddev
    ).to(device)


    dummy_x = torch.zeros(1, 1, image_size, image_size, device=device)
    with torch.no_grad():
        _, dummy_feat = D(dummy_x)
    d_feat_ch = dummy_feat.size(1)


    q_hidden_ch = mcfg.get("q_hidden_ch", 128)
    Q = QNetwork(
        in_features=d_feat_ch,
        c_cat=c_cat,
        c_cont=c_cont,
        hidden_ch=q_hidden_ch
    ).to(device)


    surrogate_ckpt_setting = scfg.get("checkpoint", tcfg.get("surrogate_ckpt", "checkpoints/surrogate.pth"))
    surrogate = FEMSurrogate(in_channels=1, base_ch=32, n_factors=3).to(device)

    if surrogate_ckpt_setting and (ROOT / surrogate_ckpt_setting).exists():
        surr_ckpt_path = ROOT / surrogate_ckpt_setting
        print(f"[INFO] Loading frozen Surrogate CNN from: {surr_ckpt_path}")
        surr_ckpt = torch.load(surr_ckpt_path, map_location=device, weights_only=False)
        surrogate.load_state_dict(surr_ckpt.get("model_state_dict", surr_ckpt))
        surrogate.eval()
        for param in surrogate.parameters():
            param.requires_grad = False
    else:
        if lambda_surr > 0.0:
            print("[INFO] Surrogate checkpoint not found or disabled in config. Surrogate loss will be inactive.")
        lambda_surr = 0.0


    csv_path = str(ROOT / dcfg.get("csv_path", dcfg.get("labels_path", "data/canonical_dataset/labels_kc.csv")))
    image_dir = str(ROOT / dcfg.get("image_dir", dcfg.get("root", "data/canonical_dataset/images")))

    val_frac = float(dcfg.get("val_fraction", dcfg.get("val_frac", 0.2)))
    train_loader = build_dataloader(
        csv_path=csv_path,
        image_dir=image_dir,
        image_size=image_size,
        batch_size=batch_size,
        split="train",
        val_frac=val_frac,
        seed=seed,
        augment=True,
        split_manifest=str(ROOT / dcfg["split_manifest"]) if dcfg.get("split_manifest") else None,
    )
    if len(train_loader) == 0:
        raise ValueError("Training DataLoader is empty; reduce batch_size")


    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(beta1, beta2))
    opt_gq = torch.optim.Adam(
        list(G.parameters()) + list(Q.parameters()),
        lr=lr_g,
        betas=(beta1, beta2)
    )
    resume_contract = make_resume_contract(
        train_loader,
        model={"z_dim": z_dim, "c_cat": c_cat, "c_cont": c_cont, "image_size": image_size,
               "g_base_ch": g_base_ch, "d_base_ch": d_base_ch, "d_n_layers": d_n_layers,
               "use_spectral_norm": use_spectral_norm, "minibatch_stddev": minibatch_stddev,
               "q_hidden_ch": q_hidden_ch},
        losses={"adv": lambda_adv, "info_cat": lambda_info_cat, "info_cont": lambda_info_cont,
                "per_dim_weights": per_dim_weights, "conn": lambda_conn, "pore": lambda_pore,
                "strut": lambda_strut, "smooth": lambda_smooth, "surr": lambda_surr,
                **({"binary": lambda_binary} if lambda_binary > 0 else {}),
                **({"fragments": lambda_fragments} if lambda_fragments > 0 else {}),
                **({"cont_logvar_floor": cont_logvar_floor} if cont_logvar_floor is not None else {}),

                **({"connectivity_mode": connectivity_mode} if connectivity_mode != "legacy" else {}),
                "alignment": alignment_contract(lcfg),
                "surrogate_sha256": hashlib.sha256(
                    (ROOT / surrogate_ckpt_setting).read_bytes()).hexdigest() if lambda_surr > 0 else None},
        optimizer={"lr_g": lr_g, "lr_d": lr_d, "betas": [beta1, beta2],
                   **({"ema_decay": ema_decay} if ema_decay > 0 else {}),
                   **({"r1_gamma": r1_gamma, "r1_every": r1_every} if r1_gamma > 0 else {})},
        warmup_iters=warmup_iters, seed=seed, device=device,
    )
    G_ema = None
    if ema_decay > 0:
        G_ema = copy.deepcopy(G).eval()
        for param in G_ema.parameters():
            param.requires_grad_(False)
        print(f"[INFO] EMA generator enabled (decay={ema_decay}); saved as g_ema_state_dict")
    if r1_gamma > 0:
        print(f"[INFO] Lazy R1 penalty enabled (gamma={r1_gamma}, every {r1_every} D steps)")


    out_dir_path = iocfg.get("output_dir", f"outputs/{profile_name}")
    ckpt_dir_path = iocfg.get("ckpt_dir", f"checkpoints/{profile_name}")

    out_dir = ROOT / out_dir_path
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT / ckpt_dir_path
    ckpt_dir.mkdir(parents=True, exist_ok=True)


    start_step = 1
    resume_state = None
    resume_arg = getattr(args, "resume", None) or tcfg.get("resume", None)
    if resume_arg:
        resume_path = None
        if isinstance(resume_arg, str) and resume_arg.lower() in ("auto", "latest", "true"):

            resume_path = ckpt_dir / f"{profile_name}_final.pth"
        else:
            cand = Path(resume_arg) if Path(resume_arg).is_absolute() else ROOT / resume_arg
            if cand.exists():
                resume_path = cand

        if resume_path and resume_path.exists():
            print(f"[INFO] Resuming training from checkpoint: {resume_path}")
            ckpt = torch.load(resume_path, map_location=device, weights_only=False)
            validate_alignment_resume(ckpt, lcfg)
            validate_resume_checkpoint(ckpt, resume_contract)
            resume_state = ckpt["training_state"]
            G.load_state_dict(ckpt["g_state_dict"], strict=True)
            D.load_state_dict(ckpt["d_state_dict"], strict=True)
            Q.load_state_dict(ckpt["q_state_dict"], strict=True)
            opt_gq.load_state_dict(ckpt["opt_gq_state_dict"])
            opt_d.load_state_dict(ckpt["opt_d_state_dict"])
            if G_ema is not None:
                if "g_ema_state_dict" not in ckpt:
                    raise ValueError("EMA is enabled but the resume checkpoint has no g_ema_state_dict")
                G_ema.load_state_dict(ckpt["g_ema_state_dict"], strict=True)
            start_step = ckpt["step"] + 1
            print(f"[INFO] Resumed state loaded successfully. Continuing from step {start_step}/{total_iters}.")
        else:
            raise FileNotFoundError(f"Resume target not found: {resume_arg}")

    if start_step > total_iters:
        print(f"[WARNING] start_step ({start_step}) > total_iters ({total_iters}). Training is already complete or total_iters should be increased.")
        return


    if resume_state is not None:
        fixed_z, fixed_cat_oh, fixed_cont = [t.to(device) for t in resume_state["fixed_codes"]]
        epoch_rng = resume_state["epoch_rng"]
        batches_consumed = resume_state["batches_consumed"]
        data_iter = restore_data_iterator(train_loader, epoch_rng, batches_consumed, resume_state["rng"])
    else:
        fixed_z, _, fixed_cat_oh, fixed_cont = G.sample_codes(16, device)
        epoch_rng = capture_rng()
        batches_consumed = 0
        data_iter = iter(train_loader)
    log_dir = ROOT / iocfg.get("log_dir", str(Path(out_dir_path) / "logs"))
    history = TrainingCSV(log_dir, start_step, extra_fields=("loss_binary", "loss_fragments"))
    print(f"[INFO] Saving training metrics to: {history.path}")

    print(f"[INFO] Starting training from step {start_step} to {total_iters} iterations (batch_size={batch_size})...")
    pbar = tqdm(range(start_step, total_iters + 1), desc=f"PI-InfoGAN [{profile_name}]", initial=start_step - 1, total=total_iters)

    for step in pbar:

        warmup_scale = min(1.0, step / float(max(1, warmup_iters)))


        try:
            batch = next(data_iter)
        except StopIteration:
            epoch_rng = capture_rng()
            batches_consumed = 0
            data_iter = iter(train_loader)
            batch = next(data_iter)
        batches_consumed += 1

        real_imgs = batch["image"].to(device)
        real_factors = batch["factors"].to(device)
        cur_batch_size = real_imgs.size(0)


        z, cat_idx, cat_oh, cont = G.sample_codes(cur_batch_size, device)
        with torch.no_grad():
            fake_imgs = G(z, cat_oh, cont)

        real_aug = diff_augment(real_imgs)
        fake_aug = diff_augment(fake_imgs)

        d_real, _ = D(real_aug)
        d_fake, _ = D(fake_aug.detach())

        loss_d = hinge_d_loss(d_real, d_fake)
        loss_d_total = loss_d
        if r1_gamma > 0 and step % r1_every == 0:

            real_r1 = real_aug.detach().requires_grad_(True)
            d_real_r1, _ = D(real_r1)
            grad_real, = torch.autograd.grad(d_real_r1.sum(), real_r1, create_graph=True)
            r1_penalty = grad_real.square().flatten(1).sum(1).mean()
            loss_d_total = loss_d + 0.5 * r1_gamma * r1_every * r1_penalty

        opt_d.zero_grad()
        loss_d_total.backward()
        opt_d.step()


        z, cat_idx, cat_oh, cont = G.sample_codes(cur_batch_size, device)
        fake_imgs = G(z, cat_oh, cont)
        fake_aug = diff_augment(fake_imgs)

        d_fake_g, _ = D(fake_aug)
        loss_g_adv = lambda_adv * hinge_g_loss(d_fake_g)


        _, feat_clean = D(fake_imgs)
        cat_logits, cont_mu, cont_logvar = Q(feat_clean)
        loss_info_val, log_info_dict = info_loss(
            cat_logits=cat_logits,
            cat_targets_idx=cat_idx,
            cont_mu=cont_mu,
            cont_targets=cont,
            cont_logvar=cont_logvar,
            w_cat=lambda_info_cat,
            w_cont=lambda_info_cont,
            per_dim_weights=per_dim_weights,
            cont_logvar_floor=cont_logvar_floor,
        )


        rho = (fake_imgs + 1.0) / 2.0
        loss_c = connectivity_loss(rho, mode=connectivity_mode)
        loss_p = pore_loss(rho, mode=connectivity_mode)
        loss_st = strut_loss(rho)
        loss_sm = smoothness_loss(rho)
        loss_binary = binarity_loss(rho) if lambda_binary > 0 else rho.sum() * 0.0
        loss_fragments = fragment_count_loss(rho) if lambda_fragments > 0 else rho.sum() * 0.0
        loss_phys = warmup_scale * (
            lambda_conn * loss_c +
            lambda_pore * loss_p +
            lambda_strut * loss_st +
            lambda_smooth * loss_sm +
            lambda_binary * loss_binary +
            lambda_fragments * loss_fragments
        )


        if lambda_surr > 0.0:

            vf_target = 0.25 + 0.40 * (cont[:, 0:1] + 1.0) * 0.5
            ang_target = (cont[:, 1:2] + 1.0) * 0.5
            w_target = (cont[:, 2:3] + 1.0) * 0.5
            fake_factors = torch.cat([vf_target, ang_target, w_target], dim=1)

            surr_preds = surrogate(fake_imgs, fake_factors)

            comp_log_target = 9.5 + 2.0 * (cont[:, 0] + 1.0) * 0.5
            loss_surr = warmup_scale * lambda_surr * torch.mean((surr_preds[:, 0] - comp_log_target) ** 2)
        else:
            loss_surr = torch.tensor(0.0, device=device)


        align_metrics = {}
        if lambda_property > 0.0 and step >= property_start:
            loss_align, align_metrics = property_alignment_loss(
                rho, cont, directional_axis=property_axis, directional_anchor_frac=property_anchor,
                connectivity_mode=connectivity_mode,
            )
            loss_align_weighted = lambda_property * loss_align
        elif lambda_align_porosity > 0.0:
            loss_align, align_metrics = porosity_alignment_loss(
                rho, cont, code_idx=align_code_idx, p_min=align_p_min, p_max=align_p_max
            )
            loss_align_weighted = warmup_scale * lambda_align_porosity * loss_align
        else:
            loss_align = torch.tensor(0.0, device=device)
            loss_align_weighted = torch.tensor(0.0, device=device)


        loss_g = loss_g_adv + loss_info_val + loss_phys + loss_surr + loss_align_weighted

        opt_gq.zero_grad()
        loss_g.backward()
        opt_gq.step()

        if G_ema is not None:

            decay = min(ema_decay, (1.0 + step) / (10.0 + step))
            with torch.no_grad():
                for p_ema, p in zip(G_ema.parameters(), G.parameters()):
                    p_ema.lerp_(p.detach(), 1.0 - decay)
                for b_ema, b in zip(G_ema.buffers(), G.buffers()):
                    b_ema.copy_(b)


        if step % log_every == 0 or step == total_iters:
            postfix_dict = {
                "Loss_D": f"{loss_d.item():.4f}",
                "Loss_G": f"{loss_g.item():.4f}",
                "Info": f"{loss_info_val.item():.4f}",
                "Phys": f"{loss_phys.item():.4f}",
            }
            if lambda_align_porosity > 0.0:
                postfix_dict["Align"] = f"{loss_align.item():.4f}"
                postfix_dict["P_MAE"] = f"{align_metrics['porosity_mae']:.4f}"
            if lambda_property > 0.0 and step >= property_start:
                postfix_dict["Align"] = f"{loss_align.item():.4f}"
                for j in range(3):
                    postfix_dict[f"Corr_c{j+1}"] = f"{align_metrics[f'property_corr_dim{j}']:.3f}"
            pbar.set_postfix(postfix_dict)
            history.append({
                "step": step, "loss_d": loss_d.item(), "loss_g": loss_g.item(),
                "loss_g_adv": loss_g_adv.item(), "loss_info": loss_info_val.item(),
                "loss_phys": loss_phys.item(), "loss_surr": loss_surr.item(),
                "loss_binary": loss_binary.item(), "loss_fragments": loss_fragments.item(),
                "loss_align": loss_align.item(), "loss_align_weighted": loss_align_weighted.item(),
                **{f"Corr_c{j+1}": align_metrics.get(f"property_corr_dim{j}", "") for j in range(3)},
                "porosity_mae": align_metrics.get("porosity_mae", ""),
            })


            with torch.no_grad():
                G.eval()
                samples = G(fixed_z, fixed_cat_oh, fixed_cont)
                G.train()
                sample_grid = vutils.make_grid(samples, nrow=4, normalize=True, value_range=(-1, 1))
                vutils.save_image(sample_grid, out_dir / f"sample_step_{step:05d}.png")

        if step % ckpt_every == 0 or step == total_iters:
            final_ckpt_path = ckpt_dir / f"{profile_name}_final.pth"
            ckpt_dict = {
                "seed": seed,
                "per_dim_weights": per_dim_weights,
                "config": {**cfg, "io": iocfg, "loss": {**lcfg, "per_dim_weights": per_dim_weights},
                           "train": {**tcfg, "total_iters": total_iters, "batch_size": batch_size}},
                "step": step,
                "profile": profile_name,
                "alignment_contract": alignment_contract(lcfg),
                "resume_contract": resume_contract,
                "training_state": {
                    "rng": capture_rng(), "epoch_rng": epoch_rng,
                    "batches_consumed": batches_consumed,
                    "fixed_codes": [t.detach().cpu() for t in (fixed_z, fixed_cat_oh, fixed_cont)],
                },
                "g_state_dict": G.state_dict(),
                "d_state_dict": D.state_dict(),
                "q_state_dict": Q.state_dict(),
                "opt_gq_state_dict": opt_gq.state_dict(),
                "opt_d_state_dict": opt_d.state_dict(),
            }
            if G_ema is not None:
                ckpt_dict["g_ema_state_dict"] = G_ema.state_dict()
            torch.save(ckpt_dict, final_ckpt_path)

    print(f"\n[DONE] Training complete! Final checkpoint saved to: {ckpt_dir / f'{profile_name}_final.pth'}")


if __name__ == "__main__":
    train()
