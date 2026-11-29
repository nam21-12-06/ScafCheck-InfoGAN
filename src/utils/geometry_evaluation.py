"""Measures topology and morphology in scaffold images."""

import numpy as np
import torch
from scipy.stats import rankdata

from src.losses.alignment import differentiable_geometry_properties
from src.utils.metrics import directional_percolation_rate


PROPERTIES = ("strut_erosion_proxy", "pore_size_erosion_proxy",
              "solid_connectivity_soft_proxy", "solid_connectivity_hard_span")


@torch.no_grad()
def measure_geometry(rho, loss_config, batch_size=8):
    if batch_size < 1:
        raise ValueError("Geometry measurement batch size must be positive")
    if loss_config.get("property_align_mode", "directional_connectivity") != "directional_connectivity":
        raise ValueError("Geometry evaluation only supports directional_connectivity")
    axis = int(loss_config.get("property_align_directional_axis", 0))
    anchor = float(loss_config.get("property_align_anchor_frac", .25))
    values = []
    for chunk in rho.split(batch_size):
        soft = differentiable_geometry_properties(
            chunk, directional_axis=axis, directional_anchor_frac=anchor,
            connectivity_mode=loss_config.get("connectivity_mode", "legacy"),
        ).cpu().numpy()
        _, hard = directional_percolation_rate(
            chunk, threshold=.5, solid_axis=axis, pore_axis=1-axis, anchor_frac=anchor,
        )
        values.append(np.column_stack([soft, hard["solid_percolation"]]))
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise ValueError("Geometry measurements must be finite")
    return result


def correlation(x, y, *, ranked=False):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if np.ptp(x) <= 1e-8 or np.ptp(y) <= 1e-8:
        return None
    if ranked:
        x, y = rankdata(x), rankdata(y)
    return float(np.clip(np.corrcoef(x, y)[0, 1], -1, 1))


def correlation_matrix(codes, properties, *, ranked=False):
    return {f"c{j+1}": {name: correlation(codes[:, j], properties[:, k], ranked=ranked)
                         for k, name in enumerate(PROPERTIES)} for j in range(3)}


@torch.no_grad()
def evaluate_geometry_alignment(generator, rho, codes, loss_config, *, seed=42,
                                n_inputs=8, n_steps=11, batch_size=8):

    if generator.c_cont != 3 or n_inputs < 1 or n_steps < 2 or batch_size < 1:
        raise ValueError("Require c_cont=3, n_inputs>=1, n_steps>=2 and batch_size>=1")
    codes = np.asarray(codes, dtype=float)
    if codes.shape != (len(rho), 3) or not np.isfinite(codes).all():
        raise ValueError("Geometry evaluation requires finite sampled codes (N,3)")
    device = next(generator.parameters()).device
    was_training = generator.training
    try:
        generator.eval()
        pooled = measure_geometry(rho.to(device), loss_config, batch_size)
        rng = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(n_inputs, generator.z_dim, generator=rng, device=device)
        base = torch.rand(n_inputs, 3, generator=rng, device=device) * 2 - 1
        categories = torch.arange(n_inputs, device=device) % generator.c_cat
        one_hot = torch.nn.functional.one_hot(categories, generator.c_cat).float()
        values = torch.linspace(-1, 1, n_steps, device=device)
        sweeps = {}
        for dim in range(3):
            trajectories = []
            for value in values:
                cont = base.clone()
                cont[:, dim] = value
                chunks = []
                for start in range(0, n_inputs, batch_size):
                    end = start + batch_size
                    images = generator(noise[start:end], one_hot[start:end], cont[start:end])
                    chunks.append(measure_geometry((images + 1) / 2, loss_config, batch_size))
                trajectories.append(np.concatenate(chunks))
            trajectories = np.stack(trajectories)
            metrics = {}
            for k, name in enumerate(PROPERTIES):
                y = trajectories[:, :, k]
                ranges = np.ptp(y, axis=0)
                active = ranges > 1e-8
                pearson = [correlation(values.cpu().numpy(), y[:, i]) for i in range(n_inputs)]
                spearman = [correlation(values.cpu().numpy(), y[:, i], ranked=True) for i in range(n_inputs)]
                metrics[name] = {
                    "role": "intended" if k == dim or (dim == 2 and k == 3) else "cross_effect",
                    "start_mean": float(y[0].mean()), "end_mean": float(y[-1].mean()),
                    "endpoint_change_mean": float((y[-1] - y[0]).mean()),
                    "range_mean": float(ranges.mean()), "range_max": float(ranges.max()),
                    "active_fraction": float(active.mean()),
                    "pearson_mean": float(np.mean([r for r in pearson if r is not None])) if any(r is not None for r in pearson) else None,
                    "spearman_mean": float(np.mean([r for r in spearman if r is not None])) if any(r is not None for r in spearman) else None,
                    "increasing_monotonic_active_fraction": float(np.all(np.diff(y, axis=0)[:, active] >= -1e-8, axis=0).mean()) if active.any() else None,
                }
            sweeps[f"c{dim+1}"] = {"metrics": metrics,
                                      "trajectories_steps_inputs_properties": trajectories.tolist()}
        return {
            "config_source": "checkpoint", "mode": "directional_connectivity",
            "semantics": {"c1": PROPERTIES[0], "c2": PROPERTIES[1], "c3": PROPERTIES[2]},
            "property_order": list(PROPERTIES), "threshold": .5,
            "directional_axis": int(loss_config.get("property_align_directional_axis", 0)),
            "anchor_fraction": float(loss_config.get("property_align_anchor_frac", .25)),
            "sampled_association": {"n_samples": len(codes),
                "pearson": correlation_matrix(codes, pooled),
                "spearman": correlation_matrix(codes, pooled, ranked=True)},
            "controlled_sweeps": {"seed": seed, "n_inputs": n_inputs, "n_steps": n_steps,
                "code_values": values.cpu().tolist(), "background_codes": base.cpu().tolist(),
                "categories": categories.cpu().tolist(), "sweeps": sweeps},
            "notes": [
                "Strut/pore measures are dimensionless erosion-survival proxies, not physical sizes.",
                "Soft connectivity uses kernel=5 and can bridge narrow gaps; hard spanning uses 4-connected binary components.",
                "Hard spanning checks anchor bands, not necessarily the actual outer edges.",
                "Sweeps hold noise, category and other continuous codes fixed per input.",
                "Constant trajectories have null correlation and null active monotonicity; they are not successful control.",
                "Cross-effect ranges are property-specific; no automatic independence or physical-validation claim.",
            ],
        }
    finally:
        generator.train(was_training)
