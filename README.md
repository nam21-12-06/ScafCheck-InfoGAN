# ScafCheck-InfoGAN

Code for training and auditing a physics-informed InfoGAN for 2D bone scaffold generation, covering soft connectivity penalties, geometric validity, latent-code interventions, and compliance surrogates. All connectivity, porosity, and permeability checks are 2D raster proxies rather than finite-element or clinical validation.

## Repository layout

```text
configs/                 Training and smoke-test YAML configurations
data/canonical_dataset/  100 density fields (256x256 PNG + NPY), labels, and split manifests
scripts/                 Training, evaluation, and paper table/figure entry points
src/                     Data loading, models, losses, evaluation protocol, and XAI traversals
tests/                   Automated test suite
requirements.txt         Python dependencies
```

The dataset contains 100 images grouped into 20 geometry groups (5 images per group). `data/canonical_dataset/splits_geometry_v1.json` defines the 12/4/4 geometry-group train/val/test split (60/20/20 images); the three baseline GANs use the ungrouped 80/20 row split (`seed=42`, `val_frac=0.2`). Trained checkpoints are not distributed with this repository and are generated from scratch below.

## Setup and quick verification

Run all commands from the repository root using Python >= 3.10:

```bash
python -m pip install -r requirements.txt
```

Select a PyTorch build matching your hardware (CUDA GPU is strongly recommended for full 50,000-iteration GAN training; CPU is sufficient for tests, audits, and evaluation).

Run the test suite:

```bash
python -m pytest
```

Two tests in `tests/test_surrogate_r2.py` are skipped until `checkpoints/surrogate.pth` is trained, and one CUDA test in `tests/test_week1_data.py` is skipped when no GPU is present.

Optional 500-iteration training smoke test:

```bash
python scripts/train_gan.py --config configs/b0_pilot.yaml
```

## Full reproduction

### 1. Immediate audits (no training required)

Reproduce the raw numbers for **Table I** (soft-vs-hard connectivity audit) and **Table IV** (parameter-only compliance baselines):

```bash
python scripts/connectivity_fidelity.py                   # -> Table I (outputs/connectivity_fidelity/report.json)
python scripts/eval_surrogate_baselines.py --checkpoints  # -> Table IV baseline rows (outputs/surrogate_baselines/report.{json,md})
```

### 2. Pretraining and GAN training

First pretrain the generator on procedural topology fields (`checkpoints/pretrain_generator.pt`):

```bash
python scripts/pretrain_generator.py
```

Next train the three baseline models (**Table II, Table III, Fig. 2, Fig. 3**) and the two strict-connectivity / recovery experiments (**Section VI-C, Table V**) for 50,000 iterations each:

```bash
# Baseline models (Table II, Table III, Fig. 2, Fig. 3)
python scripts/train_gan.py --config configs/b0_baseline.yaml
python scripts/train_gan.py --config configs/b0_baseline.yaml --run_name c2_recovery_w141 --per_dim_weights 1 4 1
python scripts/train_gan.py --config configs/exp_align_c1_porosity.yaml

# Strict-connectivity & recovery experiments (Section VI-C, Table V)
python scripts/train_gan.py --config configs/exp_geometry_reference_recipe.yaml
python scripts/train_gan.py --config configs/exp_strict_geom_sharp_fragments_50k.yaml
```

Notes:
* All five configs set `loss.surr: 0.0`, so GAN training does not depend on surrogate checkpoints.
* `train_gan.py` refuses to start in a non-empty output or checkpoint directory; pass a new `--run_name` or `--resume`.
* `configs/exp_align_geometry.yaml` is an intermediate experimental config without EMA/R1, distinct from the strict reference recipe above.

### 3. Compliance surrogates

Train the row-split CNN (leakage diagnostic) and the geometry-group-split CNN (**Table IV**) using the exact checkpoint paths expected by the baseline audit script:

```bash
python scripts/train_surrogate.py --checkpoint checkpoints/surrogate.pth  # Table IV: CNN, row-split training
python scripts/train_surrogate.py --split_manifest data/canonical_dataset/splits_geometry_v1.json --checkpoint checkpoints/surrogate_geometry_grouped_normfix.pth  # Table IV: CNN, group-split training
```

### 4. Evaluation, latent interventions, and paper outputs

Evaluate generation validity, spanning, Q-MIG, and memorisation on 512 fixed latents (`n=512`, `latent_seed=20260911`):

```bash
# Table II metrics & Fig. 2 sample grids (outputs/<run>/eval_ci/test/fake_grid.png)
python scripts/evaluate_with_ci.py --checkpoint checkpoints/b0_baseline/b0_baseline_final.pth
python scripts/evaluate_with_ci.py --checkpoint checkpoints/c2_recovery_w141/c2_recovery_w141_final.pth
python scripts/evaluate_with_ci.py --checkpoint checkpoints/exp_align_c1_porosity/exp_align_c1_porosity_final.pth

# Section VI-C metrics for strict-connectivity and recovery runs (raw + EMA)
python scripts/evaluate_with_ci.py --checkpoint checkpoints/exp_geometry_reference_recipe/exp_geometry_reference_recipe_final.pth --generator raw
python scripts/evaluate_with_ci.py --checkpoint checkpoints/exp_geometry_reference_recipe/exp_geometry_reference_recipe_final.pth --generator ema
python scripts/evaluate_with_ci.py --checkpoint checkpoints/exp_strict_geom_sharp_fragments_50k/exp_strict_geom_sharp_fragments_50k_final.pth --generator raw
python scripts/evaluate_with_ci.py --checkpoint checkpoints/exp_strict_geom_sharp_fragments_50k/exp_strict_geom_sharp_fragments_50k_final.pth --generator ema
```

Note: only the last two configs enable EMA (`ema_decay: 0.995`); passing `--generator ema` to the three baseline checkpoints will raise an error.

Run controlled one-code interventions (`32` inputs, random background codes) and bootstrap confidence intervals:

```bash
# Table III: latent interventions for the three baseline models
python scripts/find_c_meaning.py --ckpt checkpoints/b0_baseline/b0_baseline_final.pth --config configs/b0_baseline.yaml --output_dir outputs/b0_baseline/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/b0_baseline/code_meaning_random/measurements.csv

python scripts/find_c_meaning.py --ckpt checkpoints/c2_recovery_w141/c2_recovery_w141_final.pth --config configs/b0_baseline.yaml --output_dir outputs/c2_recovery_w141/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/c2_recovery_w141/code_meaning_random/measurements.csv

python scripts/find_c_meaning.py --ckpt checkpoints/exp_align_c1_porosity/exp_align_c1_porosity_final.pth --config configs/exp_align_c1_porosity.yaml --output_dir outputs/exp_align_c1_porosity/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/exp_align_c1_porosity/code_meaning_random/measurements.csv
```

For the strict-connectivity and recovery runs (**Section VI-C**), evaluate both `raw` and `ema` using separate `--output_dir` paths (for example `code_meaning_random` and `code_meaning_random_ema`):

```bash
# Section VI-C: latent interventions (raw + EMA)
python scripts/find_c_meaning.py --ckpt checkpoints/exp_geometry_reference_recipe/exp_geometry_reference_recipe_final.pth --config configs/exp_geometry_reference_recipe.yaml --generator raw --output_dir outputs/exp_geometry_reference_recipe/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/exp_geometry_reference_recipe/code_meaning_random/measurements.csv

python scripts/find_c_meaning.py --ckpt checkpoints/exp_geometry_reference_recipe/exp_geometry_reference_recipe_final.pth --config configs/exp_geometry_reference_recipe.yaml --generator ema --output_dir outputs/exp_geometry_reference_recipe/code_meaning_random_ema --base_mode random
python scripts/intervention_ci.py --measurements outputs/exp_geometry_reference_recipe/code_meaning_random_ema/measurements.csv

python scripts/find_c_meaning.py --ckpt checkpoints/exp_strict_geom_sharp_fragments_50k/exp_strict_geom_sharp_fragments_50k_final.pth --config configs/exp_strict_geom_sharp_fragments_50k.yaml --generator raw --output_dir outputs/exp_strict_geom_sharp_fragments_50k/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/exp_strict_geom_sharp_fragments_50k/code_meaning_random/measurements.csv

python scripts/find_c_meaning.py --ckpt checkpoints/exp_strict_geom_sharp_fragments_50k/exp_strict_geom_sharp_fragments_50k_final.pth --config configs/exp_strict_geom_sharp_fragments_50k.yaml --generator ema --output_dir outputs/exp_strict_geom_sharp_fragments_50k/code_meaning_random_ema --base_mode random
python scripts/intervention_ci.py --measurements outputs/exp_strict_geom_sharp_fragments_50k/code_meaning_random_ema/measurements.csv
```

Finally, run the full surrogate audit and generate the LaTeX tables and figures used in the paper:

```bash
python scripts/eval_surrogate_baselines.py --overwrite  # -> Table IV (baselines + both CNNs)
python scripts/build_paper_tables.py                    # -> paper/generated/{connectivity_table (Table I), generation_table (Table II), intervention_table (Table III), surrogate_table (Table IV)}.tex
python scripts/make_paper_figures.py                    # -> paper/figures/samples.pdf (Fig. 2) & traversal.pdf (Fig. 3)
```

## Reproducibility notes

* `scripts/connectivity_fidelity.py` and the parameter-only baselines in `scripts/eval_surrogate_baselines.py` are deterministic and reproduce the paper values directly from `data/canonical_dataset/`.
* Training scripts set fixed random seeds (`seed=42`), but do not enforce deterministic CuDNN/CUDA algorithms. Retraining the 50,000-iteration GAN runs or 800-epoch CNN surrogates on different GPUs, drivers, or PyTorch versions may produce minor numerical differences from the paper tables while preserving the study conclusions.
* `scripts/evaluate_with_ci.py` defaults to CPU and matches the training `batch_size=8` automatically because the discriminator includes a minibatch standard-deviation channel.
