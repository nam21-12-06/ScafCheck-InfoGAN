"""Computes scaffold geometry and material labels."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


LABEL_COLUMNS = [
    "image_id",
    "volume_fraction",
    "load_angle",
    "weight_w",
    "compliance",
    "permeability",
    "porosity",
]


def load_labels_csv(path: str | Path) -> Dict[str, dict]:

    path = Path(path)
    if not path.exists():
        return {}
    out: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = row["image_id"].strip()
            out[key] = {k: _parse_float(row.get(k)) for k in LABEL_COLUMNS[1:]}
            out[key]["_raw_id"] = key
    return out


def _parse_float(val: Optional[str]) -> float:
    if val is None or str(val).strip() == "":
        return float("nan")
    try:
        return float(val)
    except ValueError:
        return float("nan")


def resolve_label(image_path: Path, labels: Dict[str, dict]) -> Optional[dict]:

    if not labels:
        return None
    candidates = [image_path.name, image_path.stem]
    for key in candidates:
        if key in labels:
            return labels[key]
    return None


def labels_to_arrays(
    labels: Dict[str, dict],
    keys: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:

    if keys is None:
        keys = sorted(labels.keys())
    comp, perm = [], []
    kept = []
    for k in keys:
        row = labels.get(k)
        if row is None:
            continue
        c, p = row.get("compliance"), row.get("permeability")
        if np.isfinite(c) and np.isfinite(p):
            comp.append(c)
            perm.append(p)
            kept.append(k)
    if not kept:
        return np.array([]), np.array([]), []
    return np.array(comp, dtype=np.float64), np.array(perm, dtype=np.float64), kept


def factor_vector(label: dict) -> np.ndarray:

    vf = float(label.get("volume_fraction", np.nan))
    ang = float(label.get("load_angle", np.nan))
    w = float(label.get("weight_w", np.nan))
    if not np.isfinite(vf):
        vf = 0.25
    if not np.isfinite(ang):
        ang = 0.0
    if not np.isfinite(w):
        w = 0.0
    return np.array([vf, ang / 45.0, w], dtype=np.float32)


def comsol_factor_matrix(labels: Dict[str, dict], image_ids: List[str]) -> np.ndarray:

    rows = []
    for iid in image_ids:
        row = labels.get(iid, {})
        vf = row.get("volume_fraction", float("nan"))
        ang = row.get("load_angle", float("nan"))
        w = row.get("weight_w", float("nan"))
        if all(np.isfinite(v) for v in (vf, ang, w)):
            rows.append([vf, ang, w])
        else:
            rows.append([np.nan, np.nan, np.nan])
    return np.array(rows, dtype=np.float64)
