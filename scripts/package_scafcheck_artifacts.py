"""Creates provenance-separated ZIP archives of model artifacts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "packages"


def files_under(rel: str) -> list[Path]:
    base = ROOT / rel
    if not base.exists():
        raise FileNotFoundError(base)
    return sorted(p for p in base.rglob("*") if p.is_file() and not p.name.startswith("."
                  ) and "__pycache__" not in p.parts)


def named_files(*rels: str) -> list[Path]:
    out = [ROOT / rel for rel in rels]
    missing = [str(p) for p in out if not p.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return out


def package(name: str, files: list[Path], readme: str) -> None:
    DEST.mkdir(exist_ok=True)
    target = DEST / f"{name}.zip"
    if target.exists():
        raise FileExistsError(target)
    temp = target.with_suffix(".zip.part")
    if temp.exists():
        temp.unlink()
    files = sorted(set(files), key=lambda p: str(p.relative_to(ROOT)))
    records = []
    prefix = f"{name}/"
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=1, allowZip64=True) as archive:
            for i, path in enumerate(files, 1):
                rel = path.relative_to(ROOT).as_posix()
                digest = hashlib.sha256()
                size = 0
                with path.open("rb") as source, archive.open(prefix + rel, "w", force_zip64=True) as sink:
                    while block := source.read(4 * 1024 * 1024):
                        digest.update(block)
                        sink.write(block)
                        size += len(block)
                records.append({"path": rel, "bytes": size, "sha256": digest.hexdigest()})
                if i % 100 == 0 or i == len(files):
                    print(f"{name}: {i}/{len(files)} files", flush=True)
            archive.writestr(prefix + "README.txt", readme)
            archive.writestr(prefix + "PACKAGE_MANIFEST.json", json.dumps({
                "package": name,
                "file_count": len(records),
                "total_uncompressed_bytes": sum(r["bytes"] for r in records),
                "files": records,
            }, indent=2) + "\n")
        with zipfile.ZipFile(temp) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Corrupt ZIP entry: {bad}")
        os.replace(temp, target)
        print(f"DONE {target} ({target.stat().st_size / 2**20:.1f} MiB)", flush=True)
    except Exception:
        temp.unlink(missing_ok=True)
        raise


def main() -> None:
    if shutil.disk_usage(ROOT).free < 5 * 2**30:
        raise RuntimeError("Less than 5 GiB free; archive creation would risk a full disk")

    data = files_under("data/canonical_dataset")
    recovery = (
        files_under("outputs/exp_strict_geom_sharp_fragments_50k")
        + data + files_under("src")
        + named_files(
            "outputs/exp_strict_geom_sharp_fragments_50k_run.log",
            "outputs/exp_strict_geom_sharp_fragments_50k_resume.log",
            "checkpoints/exp_strict_geom_sharp_fragments_50k/exp_strict_geom_sharp_fragments_50k_final.pth",
            "checkpoints/pretrain_generator.pt", "checkpoints/surrogate.pth",
            "configs/exp_strict_geom_sharp_fragments_50k.yaml",
            "scripts/train_gan.py", "scripts/evaluate_with_ci.py",
            "scripts/find_c_meaning.py", "scripts/intervention_ci.py",
            "requirements.txt",
        )
    )
    package("scafcheck_recovery_50k_20261118", recovery,
            "RECOVERY ARM ONLY. Includes the complete 50k checkpoint, all training samples/logs, "
            "paired raw/EMA evaluations, controlled interventions, config, data and current code. "
            "Do not pool these results with the earlier strict arm or frozen B0 baselines. "
            "The first process stopped at step 46257; the run resumed from the step-40000 "
            "checkpoint and completed step 50000. Compare outcomes using the same latent SHA-256 "
            "recorded in eval_ci metrics.json.\n")

    strict = (
        files_under("outputs/exp_strict_geom_50k_20261115") + data
        + named_files(
            "checkpoints/exp_strict_geom_50k_20261115/exp_strict_geom_50k_20261115_final.pth",
            "configs/exp_geometry_reference_recipe.yaml",
        )
    )
    package("scafcheck_strict_50k_20261115", strict,
            "EARLIER STRICT ARM ONLY. Includes its complete checkpoint, raw/EMA evaluation, "
            "controlled interventions, training outputs and data. This arm has 0% strict validity. "
            "The config is the reference recipe; the exact historical source tree is not bundled. "
            "Do not substitute these results for the recovery run or frozen B0 baselines.\n")

    manuscript = (
        files_under("artifact/results") + files_under("artifact/configs")
        + files_under("paper/figures") + files_under("paper/generated")
        + named_files(
            "artifact/CLAIMS.md", "artifact/MANIFEST.json", "artifact/README.md",
            "paper/main.tex", "paper/main.pdf", "paper/main.bbl", "paper/references.bib",
        )
    )
    package("scafcheck_manuscript_frozen_evidence_20261118", manuscript,
            "CURRENT MANUSCRIPT + FROZEN BASELINE EVIDENCE. paper/ is the updated ScafCheck "
            "manuscript. artifact/results contains only the frozen 2026-11-13 B0, c2-weight, "
            "porosity-alignment, connectivity and surrogate results. artifact/MANIFEST.json "
            "and CLAIMS.md describe that frozen submission, not the current strict/recovery arms. "
            "Strict and recovery result files are deliberately excluded and distributed in "
            "their own ZIPs. No result rows should be pooled across archives.\n")


if __name__ == "__main__":
    main()
