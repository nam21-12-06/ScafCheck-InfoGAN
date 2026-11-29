"""Builds train and test splits by geometry group."""

import numpy as np
from PIL import Image


def build_geometry_split(image_ids, densities, *, seed=42, mse_threshold=2e-4):
    if len(image_ids) != len(densities) or len(set(image_ids)) != len(image_ids):
        raise ValueError("Require one density per unique image ID")
    if not np.isfinite(mse_threshold) or mse_threshold < 0:
        raise ValueError("MSE threshold must be finite and nonnegative")
    thumbnails = [np.asarray(Image.fromarray(np.asarray(x, dtype=np.float32)).resize(
        (64, 64), Image.Resampling.BILINEAR)) for x in densities]
    parent = list(range(len(image_ids)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(image_ids)):
        for j in range(i):
            if np.mean((thumbnails[i] - thumbnails[j]) ** 2) <= mse_threshold:
                parent[find(i)] = find(j)
    roots = sorted({find(i) for i in range(len(image_ids))})
    if len(roots) < 3:
        raise ValueError("Need at least three geometry groups for train/val/test")
    group_names = {root: f"G{n:03d}" for n, root in enumerate(roots, 1)}
    groups = {iid: group_names[find(i)] for i, iid in enumerate(image_ids)}
    shuffled = sorted(group_names.values())
    np.random.RandomState(seed).shuffle(shuffled)
    n_holdout = max(1, round(.2 * len(shuffled)))
    test, val = set(shuffled[:n_holdout]), set(shuffled[n_holdout:2*n_holdout])
    result = {"train": [], "val": [], "test": []}
    for iid in image_ids:
        group = groups[iid]
        result["test" if group in test else "val" if group in val else "train"].append(iid)
    result["geometry_groups"] = groups
    result["metadata"] = {"version": 1, "seed": seed, "n_groups": len(roots),
        "mse_threshold": mse_threshold, "thumbnail_size": 64,
        "method": "connected components of pairwise thumbnail MSE similarity",
        "note": "60/20/20 by geometry groups; sample counts may differ"}
    validate_geometry_split(result, image_ids)
    return result


def validate_geometry_split(manifest, image_ids):
    ids = []
    group_partitions = {}
    groups = manifest.get("geometry_groups", {})
    for part in ("train", "val", "test"):
        members = manifest.get(part)
        if not isinstance(members, list) or not members:
            raise ValueError(f"Split manifest requires nonempty {part} list")
        ids.extend(members)
        for iid in members:
            if iid not in groups:
                raise ValueError(f"Missing geometry group for {iid}")
            group = groups[iid]
            if group in group_partitions and group_partitions[group] != part:
                raise ValueError(f"Geometry group {group} leaks across splits")
            group_partitions[group] = part
    if len(ids) != len(set(ids)) or set(ids) != set(image_ids) or len(image_ids) != len(set(image_ids)):
        raise ValueError("Split manifest must cover dataset IDs exactly once")
