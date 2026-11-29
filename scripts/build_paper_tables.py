"""Generates manuscript tables from evaluation artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LABELS = {"b0_baseline": "B0", "c2_recovery_w141": "B0 + $w_{c_2}{=}4$",
          "exp_align_c1_porosity": "B0 + porosity align.", "exp_align_geometry": "Geometry align.",
          "exp_geometry_reference_recipe": "Geometry align. + EMA/R1"}
CNN_LABELS = {"surrogate": "CNN, row-split training",
              "surrogate_geometry_grouped_normfix": "CNN, group-split training"}
PROPS = (("porosity_density", "Porosity"), ("solid_ridge_diameter_median_px", "Strut width"),
         ("pore_ridge_diameter_median_px", "Pore width"), ("permeability_kc_proxy", "KC proxy"))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", default=["b0_baseline", "c2_recovery_w141", "exp_align_c1_porosity"])
    p.add_argument("--split", default="test")
    p.add_argument("--output_dir", default="paper/generated")
    return p.parse_args(argv)


def pct(s):
    return f"{100*s['mean']:.1f} [{100*s['ci_low']:.1f}, {100*s['ci_high']:.1f}]"


def generation_table(runs, split):
    rows, notes = [], set()
    for run in runs:
        path = ROOT / "outputs" / run / "eval_ci" / split / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        f, q, mem = m["fake"], m["q_recovery"], m["memorisation"]["fake_vs_gan_train"]
        rep = q["q_mig_over_latent_tuples"]
        r2 = " / ".join("--" if v is None else f"{v:.2f}" for v in q["cont_recovery_r2"])
        rows.append(f"{LABELS.get(run, run)} & {pct(f['validity_strict'])} & {pct(f['pore_span_axis1'])} & "
                    f"{pct(f['physical_proxy_valid'])} & {q['q_mig']:.3f} ({rep['min']:.3f}--{rep['max']:.3f}) & "
                    f"{r2} & {100*mem['fraction_iou_to_nearest_at_least_0.90']:.1f} \\\\")
        real = m["real_reference"]
        ref = m["reference"]
        if ref["warning"]:
            notes.add("reference images share geometry groups with the GAN training set")
        real_row = (f"Real ({split}, $n={ref['n_real']}$) & {pct(real['validity_strict'])} & {pct(real['pore_span_axis1'])} & "
                    f"{pct(real['physical_proxy_valid'])} & -- & -- & -- \\\\")
        n_fake = m["latents"]["n"]
    if not rows:
        return None
    caption = (f"Generated scaffolds ($n={n_fake}$ per model, identical latent tuple) with 95\\% bootstrap CIs. "
               "Geometry is a raster proxy at threshold 0.5 (25\\% anchor bands), not a COMSOL boundary-condition test. "
               "Q-MIG range is over 5 independent latent tuples. Copy = share of samples with IoU $\\geq 0.9$ "
               "to their nearest training image.")
    if notes:
        caption += " Caution: " + "; ".join(sorted(notes)) + ", so the real row is not an independent hold-out."
    return "\n".join([
        "\\begin{table*}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}", "\\label{tab:generation}",
        "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{@{}lcccccc@{}}", "\\toprule",
        "Model & Valid (\\%) & Pore span (\\%) & Valid $\\wedge$ spans (\\%) & Q-MIG & $R^2$ $c_1/c_2/c_3$ & Copy (\\%) \\\\",
        "\\midrule", *rows, "\\midrule", real_row, "\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""])


def surrogate_table():
    path = ROOT / "outputs" / "surrogate_baselines" / "report.json"
    if not path.exists():
        return None
    rep = json.loads(path.read_text(encoding="utf-8"))
    names = {"constant_train_mean": "Constant (train mean)", "metadata_linear": "Metadata, linear",
             "metadata_quadratic": "Metadata, quadratic"}
    splits = [s for s in ("val", "test") if s in rep["splits"]]
    header = "Model & " + " & ".join(f"$R^2$ {s} & err.\\ {s}" for s in splits) + " \\\\"
    keys = list(rep["splits"][splits[0]]["baselines"]) + list(rep["splits"][splits[0]]["checkpoints"])
    rows = []
    for key in keys:
        cells = []
        for s in splits:
            sp = rep["splits"][s]
            entry = sp["baselines"].get(key) or sp["checkpoints"].get(key)
            if entry is None or "error" in entry:
                cells += ["--", "--"]
                continue
            cells += [f"{entry['compliance_log']['r2']:.2f}",
                      f"{100*entry['compliance_physical_rel_error']['median']:.0f}\\%"]
        label = names.get(key) or CNN_LABELS.get(Path(key).stem, "CNN " + Path(key).stem.replace("_", "\\_"))
        leak = rep["splits"][splits[-1]]["checkpoints"].get(key, {}).get("split_geometry_groups_in_own_training_set")
        if leak:
            label += "$^\\dagger$"
        rows.append(label + " & " + " & ".join(cells) + " \\\\")
    caption = ("Compliance surrogate on unseen geometry groups (geometry-group split). Target $-\\log_{10}C$; "
               "err.\\ = median $|C_{\\mathrm{pred}}-C|/C$ in physical units. Baselines use only "
               "$[V_f, \\theta/45, w]$ fitted on the training groups. $^\\dagger$ trained on a row split that "
               "contains these geometry groups (leakage).")
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
                      "\\label{tab:surrogate}", "\\begin{tabular}{@{}l" + "cc" * len(splits) + "@{}}", "\\toprule",
                      header, "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def intervention_table(runs):
    blocks = []
    for run in runs:
        path = ROOT / "outputs" / run / "code_meaning_random" / "intervention_ci" / "effects_ci.csv"
        if not path.exists():
            continue
        with open(path, newline="", encoding="utf-8") as fh:
            rows = {(r["code"], r["property"]): r for r in csv.DictReader(fh)}
        lines = []
        for code in ("c1", "c2", "c3"):
            cells = []
            for prop, _ in PROPS:
                r = rows.get((code, prop))
                if r is None:
                    cells.append("--")
                    continue
                cell = f"{float(r['effect_sd_mean']):+.1f}"
                cells.append(f"\\textbf{{{cell}}}" if r["controls"] == "True" else cell)
            lines.append(f" & ${code[0]}_{code[1]}$ & " + " & ".join(cells) + " \\\\")
        lines[0] = f"\\multirow{{3}}{{*}}{{{LABELS.get(run, run)}}}" + lines[0]
        blocks.append("\n".join(lines))
    if not blocks:
        return None
    caption = ("Latent interventions: each code swept over 11 values on 32 inputs with random background codes. "
               "Cell = mean endpoint change in pooled SD of the property; \\textbf{bold} = 95\\% CI beyond 0.5 SD "
               "and $\\geq$90\\% of inputs move in the same direction. High Q recovery does not imply such control.")
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
                      "\\label{tab:interventions}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{@{}ll" + "r" * len(PROPS) + "@{}}", "\\toprule",
                      "Model & Code & " + " & ".join(name for _, name in PROPS) + " \\\\", "\\midrule",
                      "\n\\midrule\n".join(blocks), "\\bottomrule", "\\end{tabular}}", "\\end{table}", ""])


def connectivity_table():
    path = ROOT / "outputs" / "connectivity_fidelity" / "report.json"
    if not path.exists():
        return None
    rep = json.loads(path.read_text(encoding="utf-8"))
    leg, st = rep["modes"]["legacy"], rep["modes"]["strict"]
    syn, tim = rep["synthetic"], rep["timing"]["median_seconds_fwd_bwd"]
    rows = [
        ("Pearson $r$ with hard disconnected fraction", f"{leg['connectivity_pearson_vs_hard']:.2f}",
         f"{st['connectivity_pearson_vs_hard']:.2f}"),
        ("MAE to hard disconnected fraction", f"{leg['connectivity_mae_vs_hard']:.3f}",
         f"{st['connectivity_mae_vs_hard']:.3f}"),
        ("$\\mathcal{L}_{\\mathrm{dir}}$ on real images (all span)", f"{leg['directional_loss_mean']:.3f}",
         f"{st['directional_loss_mean']:.3f}"),
        ("$\\mathcal{L}_{\\mathrm{dir}}$, intact strut", f"{syn['intact_vertical_strut']['directional_legacy']:.2f}",
         f"{syn['intact_vertical_strut']['directional_strict']:.2f}"),
        ("$\\mathcal{L}_{\\mathrm{dir}}$, strut cut by 1 px", f"{syn['strut_with_1px_cut']['directional_legacy']:.2f}",
         f"{syn['strut_with_1px_cut']['directional_strict']:.2f}"),
        ("Time $\\mathcal{L}_{\\mathrm{conn}}$ / $\\mathcal{L}_{\\mathrm{dir}}$ (s)",
         f"{tim['connectivity_legacy']:.3f} / {tim['directional_legacy']:.3f}",
         f"{tim['connectivity_strict']:.3f} / {tim['directional_strict']:.3f}"),
    ]
    caption = (f"Fidelity of the soft connectivity losses on the {rep['n_images']} real images at "
               f"${rep['resolution']}^2$ (hard reference: 8-connected labelling at $\\rho>0.5$; mean hard "
               f"disconnected fraction {rep['hard_disconnected_fraction_mean']:.3f}, every image spans "
               "top to bottom). Time: median forward+backward pass, batch "
               f"{rep['timing']['batch']}, CPU.")
    body = [f"{a} & {b} & {c} \\\\" for a, b, c in rows]
    return "\n".join(["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{caption}}}",
                      "\\label{tab:connectivity}", "\\resizebox{\\columnwidth}{!}{%", "\\begin{tabular}{@{}lcc@{}}", "\\toprule",
                      "Quantity & Legacy & Strict \\\\", "\\midrule", *body, "\\bottomrule", "\\end{tabular}}",
                      "\\end{table}", ""])


def main(argv=None):
    args = parse_args(argv)
    out = ROOT / args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, tex in (("connectivity_table.tex", connectivity_table()),
                      ("generation_table.tex", generation_table(args.runs, args.split)),
                      ("surrogate_table.tex", surrogate_table()),
                      ("intervention_table.tex", intervention_table(args.runs))):
        if tex:
            (out / name).write_text("% Generated by scripts/build_paper_tables.py; do not edit by hand.\n" + tex,
                                    encoding="utf-8")
            written.append(name)
    print("wrote", ", ".join(written), "to", out)


if __name__ == "__main__":
    main()
