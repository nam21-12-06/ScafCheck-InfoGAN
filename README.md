# ScafCheck-InfoGAN

Code for training and auditing a physics-informed InfoGAN for two-dimensional bone scaffold generation. The evaluation covers soft connectivity, geometric validity, latent-code interventions and compliance surrogates. Raster metrics are geometric proxies, not finite-element or clinical validation.

## Repository layout

```text
configs/                 Training configurations
data/canonical_dataset/  Images, density fields, labels and split manifests
scripts/                 Training, evaluation and reporting entry points
src/data/                Dataset loading and preprocessing
src/models/              Generator, discriminator, Q network and surrogate
src/losses/              Information, physics and alignment losses
src/evaluation/          Evaluation protocol and confidence intervals
src/xai/                 Controlled latent traversals and shared utilities
src/utils/               Metrics and training state
tests/                   Automated tests
requirements.txt         Python dependencies
SOURCE_MANIFEST.json     Source-file sizes and SHA-256 hashes
```

The canonical dataset currently contains 100 images; the geometry-group split contains 60 training, 20 validation and 20 test images. The three original baseline configurations use a row split instead. Trained checkpoints and evaluation outputs are not included in this workspace and must be supplied or generated.

## Setup

Run commands from the repository root using a Python environment with the dependencies in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Select a PyTorch build appropriate for the available hardware. Full training is computationally expensive, especially with strict connectivity. Training automatically selects CUDA when available; evaluation defaults to CPU unless a device is specified.

## Training

First, pretrain the generator on synthetic topology fields. This writes `checkpoints/pretrain_generator.pt`; the GAN training script otherwise starts the generator from scratch if it cannot find a pretraining checkpoint.

```bash
python scripts/pretrain_generator.py
```

Example commands for the experiments described in the paper:

```bash
python scripts/train_gan.py --config configs/b0_baseline.yaml
python scripts/train_gan.py --config configs/b0_baseline.yaml --run_name c2_recovery_w141 --per_dim_weights 1 4 1
python scripts/train_gan.py --config configs/exp_align_c1_porosity.yaml
python scripts/train_gan.py --config configs/exp_geometry_reference_recipe.yaml
python scripts/train_gan.py --config configs/exp_strict_geom_sharp_fragments_50k.yaml
```

These configs specify 50,000 iterations and batch size 8. The last two use the geometry-group split, strict connectivity, EMA and lazy R1 regularisation. The recovery configuration adds binary-density and fragment penalties and changes the code-recovery and ranking weights. `exp_align_geometry.yaml` is another experimental configuration, not a substitute for the strict reference recipe above.

The GAN script refuses to start a new run in a nonempty output directory. Use a distinct `--run_name` for a new run or `--resume` to resume a compatible checkpoint. The pretraining script writes to a fixed checkpoint path; preserve any existing file before rerunning it.

Train row-split and geometry-group-split surrogate models with distinct checkpoint paths:

```bash
python scripts/train_surrogate.py --checkpoint checkpoints/surrogate.pth
python scripts/train_surrogate.py --split_manifest data/canonical_dataset/splits_geometry_v1.json --checkpoint checkpoints/surrogate_geometry_grouped_normfix.pth
```

## Evaluation

The connectivity fidelity audit uses the real images directly and does not require a GAN checkpoint:

```bash
python scripts/connectivity_fidelity.py
```

For each trained GAN, run the confidence-interval evaluation on its checkpoint. For example:

```bash
python scripts/evaluate_with_ci.py --checkpoint checkpoints/b0_baseline/b0_baseline_final.pth --config configs/b0_baseline.yaml
```

The default is 512 samples and the geometry-group test reference. For runs with EMA weights, evaluate the same checkpoint with `--generator raw` and `--generator ema`; the script writes separate output directories. Validity and span calculations use 4-connected components; the hard reference in the connectivity fidelity audit uses 8-connected components.

For latent interventions, use random background codes as in the paper, then bootstrap the saved measurements:

```bash
python scripts/find_c_meaning.py --ckpt checkpoints/b0_baseline/b0_baseline_final.pth --config configs/b0_baseline.yaml --output_dir outputs/b0_baseline/code_meaning_random --base_mode random
python scripts/intervention_ci.py --measurements outputs/b0_baseline/code_meaning_random/measurements.csv
```

Repeat with each model checkpoint and the appropriate config; use `--generator ema` for the EMA generator. To audit the trained surrogate checkpoints against parameter-only baselines and generate manuscript tables:

```bash
python scripts/eval_surrogate_baselines.py
python scripts/build_paper_tables.py
```

The table and figure scripts expect specific run names and output paths; inspect their arguments and input paths when using other names. New training runs need not reproduce the paper's numerical results. Keep checkpoint, configuration, split and evaluation artifacts together for provenance.

## Tests

```bash
python -m pytest
```

Tests require `pytest` in addition to the packages in `requirements.txt`.
