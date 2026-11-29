"""Saves and restores reproducible GAN training state."""

import csv
import hashlib
import json
import random
import uuid
from pathlib import Path

import numpy as np
import torch


def dataset_fingerprint(dataset):

    digest = hashlib.sha256()
    for (_, labels), density in zip(dataset.samples, dataset._cache, strict=True):
        arr = np.ascontiguousarray(density, dtype="<f4")
        metadata = json.dumps({"labels": labels, "shape": arr.shape}, sort_keys=True, allow_nan=False).encode()
        digest.update(len(metadata).to_bytes(8, "little"))
        digest.update(metadata)
        digest.update(arr.tobytes())
    return digest.hexdigest()


def make_resume_contract(loader, *, model, losses, optimizer, warmup_iters, seed, device):

    return {
        "version": 1, "model": model, "losses": losses, "optimizer": optimizer,
        "warmup_iters": warmup_iters, "seed": seed, "device": str(device),
        "data": {"sha256": dataset_fingerprint(loader.dataset),
                 "samples": len(loader.dataset), "batches": len(loader),
                 "batch_size": loader.batch_size, "num_workers": loader.num_workers,
                 "drop_last": loader.drop_last, "augment": loader.dataset.augment},
        "runtime": {"torch": str(torch.__version__), "numpy": np.__version__,
                    "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "deterministic": torch.are_deterministic_algorithms_enabled(),
                    "cudnn_deterministic": torch.backends.cudnn.deterministic,
                    "cudnn_benchmark": torch.backends.cudnn.benchmark},
    }


def validate_resume_checkpoint(checkpoint, contract):

    required = ("g_state_dict", "d_state_dict", "q_state_dict", "opt_gq_state_dict",
                "opt_d_state_dict", "step", "training_state", "resume_contract")
    missing = [key for key in required if key not in checkpoint]
    if missing:
        raise ValueError(f"Incomplete resume checkpoint; missing {missing}. Legacy checkpoints cannot provide exact resume.")
    if type(checkpoint["step"]) is not int or checkpoint["step"] < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")
    for key in required[:5]:
        if not isinstance(checkpoint[key], dict) or not checkpoint[key]:
            raise ValueError(f"Invalid or empty checkpoint state: {key}")
    for key in ("opt_gq_state_dict", "opt_d_state_dict"):
        state = checkpoint[key]
        if not isinstance(state.get("state"), dict) or not state.get("param_groups"):
            raise ValueError(f"Invalid optimizer checkpoint: {key}")
    saved = checkpoint["resume_contract"]
    if not isinstance(saved, dict):
        raise ValueError("Invalid resume contract")
    changed = [key for key in sorted(set(saved) | set(contract)) if saved.get(key) != contract.get(key)]
    if changed:
        raise ValueError(f"Resume configuration/data mismatch in {changed}. Use the original settings and dataset.")
    state = checkpoint["training_state"]
    fields = ("rng", "epoch_rng", "batches_consumed", "fixed_codes")
    if not isinstance(state, dict) or any(key not in state for key in fields):
        raise ValueError("Incomplete training state: RNG, epoch position and fixed codes are required")
    consumed = state["batches_consumed"]
    if type(consumed) is not int or not 0 <= consumed <= contract["data"]["batches"]:
        raise ValueError("Invalid saved DataLoader position")
    for name in ("rng", "epoch_rng"):
        rng = state[name]
        if not isinstance(rng, dict) or any(key not in rng for key in ("python", "numpy", "torch", "cuda")):
            raise ValueError(f"Incomplete RNG state: {name}")
        if not isinstance(rng["torch"], torch.Tensor) or rng["torch"].dtype != torch.uint8:
            raise ValueError(f"Invalid torch RNG state: {name}")
    fixed = state["fixed_codes"]
    model = contract["model"]
    shapes = [(16, model["z_dim"]), (16, model["c_cat"]), (16, model["c_cont"])]
    if not isinstance(fixed, (list, tuple)) or len(fixed) != 3 or any(
        not isinstance(t, torch.Tensor) or tuple(t.shape) != shape or not torch.isfinite(t).all()
        for t, shape in zip(fixed, shapes)
    ):
        raise ValueError("Invalid fixed latent codes in checkpoint")


def capture_rng():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (state[0], state[1].tolist(), state[2], state[3], state[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    name, keys, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached))
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        if not torch.cuda.is_available() or len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("RNG resume requires the same CUDA device count")
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def alignment_contract(loss):

    contract = {}
    if float(loss.get("property_align", 0)) > 0:
        contract["geometry"] = {
            "semantics": ["strut", "pore_size", "solid_directional_connectivity"],
            "weight": float(loss["property_align"]),
            "mode": loss.get("property_align_mode", "directional_connectivity"),
            "axis": int(loss.get("property_align_directional_axis", 0)),
            "anchor": float(loss.get("property_align_anchor_frac", 0.25)),
            "start": int(loss.get("property_align_start_step", 0)),
        }
    if float(loss.get("align_porosity", 0)) > 0:
        contract["porosity"] = {
            "weight": float(loss["align_porosity"]),
            "code": int(loss.get("align_code_idx", 0)),
            "min": float(loss.get("align_p_min", .4)),
            "max": float(loss.get("align_p_max", .7)),
        }
    return contract


def validate_alignment_resume(checkpoint, loss):
    saved = checkpoint.get("alignment_contract")
    if saved is None:
        config = checkpoint.get("config", {})
        if "loss" not in config and "train" not in config:
            raise ValueError("Checkpoint has no alignment metadata; cannot verify resume semantics")
        saved = alignment_contract(config.get("loss", config.get("train", {})))
    if saved != alignment_contract(loss):
        raise ValueError(f"Alignment resume mismatch: checkpoint={saved}, current={alignment_contract(loss)}")


def restore_data_iterator(loader, epoch_rng, consumed, current_rng):

    if loader.num_workers != 0:
        raise ValueError("Exact data resume requires num_workers=0")
    if not 0 <= consumed <= len(loader):
        raise ValueError("Invalid saved DataLoader position")
    restore_rng(epoch_rng)
    iterator = iter(loader)
    for _ in range(consumed):
        next(iterator)
    restore_rng(current_rng)
    return iterator


class TrainingCSV:
    fields = ["step", "loss_d", "loss_g", "loss_g_adv", "loss_info", "loss_phys",
              "loss_surr", "loss_align", "loss_align_weighted", "Corr_c1", "Corr_c2",
              "Corr_c3", "porosity_mae"]

    def __init__(self, directory, start_step, extra_fields=()):
        self.fields = [*type(self).fields, *extra_fields]
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        self.path = directory / f"train_from_{start_step:05d}_{uuid.uuid4().hex}.csv"
        with self.path.open("x", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=self.fields).writeheader()

    def append(self, row):
        with self.path.open("a", newline="", encoding="utf-8") as stream:
            csv.DictWriter(stream, fieldnames=self.fields).writerow(row)
