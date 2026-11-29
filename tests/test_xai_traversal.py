"""Tests xai traversal behavior."""

import csv
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from src.models.generator import Generator
from src.models.surrogate import FEMSurrogate
from src.xai.traversal import generate_traversal, latent_traversal, save_traversal


class ControlledGenerator(torch.nn.Module):
    z_dim, c_cat, c_cont = 4, 2, 2

    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.zeros(()))
        self.inputs = []

    def forward(self, z, cat, cont):
        self.inputs.append(tuple(x.clone() for x in (z, cat, cont)))
        return (cont[:, :1] * 0.8).reshape(-1, 1, 1, 1).expand(-1, 1, 8, 8)


class CheckedSurrogate(torch.nn.Module):
    n_factors = 3

    def forward(self, images, factors):
        assert not self.training and not torch.is_grad_enabled()
        assert images.min() >= -1 and images.max() <= 1
        assert torch.equal(factors, torch.tensor([0.5, 0.5, 0.25]).expand(len(images), -1))
        return torch.stack([torch.full((len(images),), 2.0), images.mean((1, 2, 3))], 1)


def test_sweep_fixed_inputs_and_repeatability():
    g = ControlledGenerator()
    first = generate_traversal(g, n_steps=3, seed=7, category=0, batch_size=4)
    z, cats, codes = [torch.cat([batch[i] for batch in g.inputs]) for i in range(3)]
    assert torch.equal(z, z[0].expand_as(z))
    assert torch.equal(codes[:3, 0], torch.tensor([-1., 0., 1.]))
    assert torch.count_nonzero(codes[:3, 1]) == 0
    assert torch.equal(cats[-2:], torch.eye(2))
    assert torch.count_nonzero(codes[-2:]) == 0
    g.inputs.clear()
    second = generate_traversal(g, n_steps=3, seed=7, category=1)
    assert torch.equal(g.inputs[0][0][0], z[0])
    assert g.training
    assert [r['value'] for r in first] == [r['value'] for r in second]


def test_phase_convention_and_surrogate_decode():
    g, s = ControlledGenerator(), CheckedSurrogate()
    rows = generate_traversal(g, n_steps=3, surrogate=s,
                              surrogate_factors=[0.5, 0.5, 0.25], perm_mean=100, perm_std=10)
    assert [r['porosity_density'] for r in rows[:3]] == pytest.approx([0.9, 0.5, 0.1])
    assert [r['porosity_binary'] for r in rows[:3]] == [1, 0, 0]
    assert rows[0]['pred_compliance'] == pytest.approx(0.01)
    assert [r['pred_permeability'] for r in rows[:3]] == pytest.approx([92, 100, 108])
    assert g.training and s.training


@pytest.mark.parametrize('kwargs', [
    {'n_steps': 1}, {'threshold': 0}, {'threshold': float('nan')},
    {'category': 2}, {'continuous_base': [0]},
    {'surrogate': CheckedSurrogate()},
    {'surrogate': CheckedSurrogate(), 'perm_mean': 100, 'perm_std': 0},
    {'surrogate': CheckedSurrogate(), 'perm_mean': 100, 'perm_std': 10},
])
def test_invalid_inputs(kwargs):
    with pytest.raises(ValueError):
        generate_traversal(ControlledGenerator(), **kwargs)


def test_cli_outputs_and_preserves_existing_results(tmp_path):
    root = Path(__file__).resolve().parents[1]
    cfg = {'model': {'z_dim': 4, 'c_cat': 2, 'c_cont': 2, 'g_base_ch': 2},
           'data': {'image_size': 16, 'seed': 7}}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    checkpoint = tmp_path / 'generator.pth'
    torch.save({'g_state_dict': Generator(z_dim=4, c_cat=2, c_cont=2,
               image_size=16, base_ch=2).state_dict()}, checkpoint)
    surrogate = FEMSurrogate(base_ch=2, n_factors=3)
    with torch.no_grad():
        for parameter in surrogate.parameters():
            parameter.zero_()
        surrogate.compliance_head[-1].bias.fill_(2)
        surrogate.perm_head[-1].bias.fill_(0.8)
    surrogate_path = tmp_path / 'surrogate.pth'
    torch.save({'model_state_dict': surrogate.state_dict(), 'perm_mean': 100,
                'perm_std': 10, 'n_factors': 3}, surrogate_path)
    out = tmp_path / 'results'
    command = [sys.executable, '-B', str(root / 'src/xai/traversal.py'),
               '--config', str(config), '--ckpt', str(checkpoint), '--output_dir', str(out),
               '--category', '1', '--n_steps', '3', '--device', 'cpu',
               '--surrogate', str(surrogate_path), '--surrogate_factors', '0.5', '22.5', '0.25',
               '--continuous_base', '0.5', '-0.5']
    result = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert {p.name for p in out.iterdir()} == {
        'traversal_cont_0.png', 'traversal_cont_1.png',
        'traversal_cat.png', 'traversal_properties.csv'}
    assert all(p.stat().st_size > 0 for p in out.iterdir())
    with (out / 'traversal_properties.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 8
    assert all(row['seed'] == '7' and row['baseline_category'] == '1' for row in rows)
    assert float(rows[0]['factor_1']) == pytest.approx(0.5)
    assert float(rows[0]['pred_compliance']) == pytest.approx(0.01)
    assert float(rows[0]['pred_permeability']) == pytest.approx(108)
    original = (out / 'traversal_properties.csv').read_bytes()
    repeated = subprocess.run(command, cwd=root, capture_output=True, text=True)
    assert repeated.returncode != 0 and 'FileExistsError' in repeated.stderr
    assert (out / 'traversal_properties.csv').read_bytes() == original
    invalid = command[:command.index('--continuous_base')] + ['--continuous_base', '0']
    result = subprocess.run(invalid, cwd=root, capture_output=True, text=True)
    assert result.returncode == 2
    assert '--continuous_base must have c_cont' in result.stderr
    assert 'Traceback' not in result.stderr
    print(f'Preview: {out / "traversal_cont_0.png"}')


def test_empty_records_and_wrapper(tmp_path):
    with pytest.raises(ValueError, match='No traversal records'):
        save_traversal([], tmp_path)
    paths = latent_traversal(ControlledGenerator(), tmp_path, n_steps=3)
    assert set(paths) == {'cont_0', 'cont_1', 'cat', 'properties'}
    assert all(Path(path).exists() for path in paths.values())


def test_modes_restored_when_surrogate_fails():
    class BrokenSurrogate(CheckedSurrogate):
        def forward(self, images, factors):
            raise RuntimeError('inference failed')
    g, surrogate = ControlledGenerator(), BrokenSurrogate()
    with pytest.raises(RuntimeError, match='inference failed'):
        generate_traversal(g, surrogate=surrogate, surrogate_factors=[0.5, 0.5, 0.25],
                           perm_mean=100, perm_std=10)
    assert g.training and surrogate.training


def test_morphology_orientation_and_phase_connectivity():
    import numpy as np
    from src.xai.traversal import morphology_properties
    image = np.zeros((32, 32))
    image[:, 12:20] = 1
    row = morphology_properties(image)
    assert row["solid_component_count"] == 1
    assert row["pore_component_count"] == 2
    assert row["solid_edge_span_vertical"] == 1
    assert row["solid_edge_span_horizontal"] == 0
    assert row["dominant_tangent_angle_deg"] == pytest.approx(90)
    assert row["gradient_tensor_anisotropy"] == pytest.approx(1)
    assert row["solid_ridge_diameter_median_px"] == pytest.approx(8)
    horizontal = morphology_properties(image.T)
    assert horizontal["dominant_tangent_angle_deg"] == pytest.approx(0)


def test_morphology_kc_matches_label_formula():
    import numpy as np
    from src.xai.traversal import morphology_properties
    from scripts.make_kozeny_labels_new import kozeny_carman
    image = np.random.default_rng(42).random((32, 32))
    row = morphology_properties(image)
    k, _, surface = kozeny_carman(image)
    assert row["permeability_kc_proxy"] == pytest.approx(k)
    assert row["surface_area_proxy"] == pytest.approx(surface)


def test_morphology_undefined_properties_are_not_fabricated():
    import numpy as np
    from src.xai.traversal import morphology_properties
    row = morphology_properties(np.zeros((16, 16)))
    assert row["solid_largest_cc_fraction"] is None
    assert row["solid_ridge_diameter_median_px"] is None
    assert row["pore_ridge_diameter_median_px"] is None
    assert row["dominant_tangent_angle_deg"] is None


def test_code_meaning_summary_separates_sweeps_and_undefined_angles():
    from scripts.find_c_meaning import summarize_effects
    records = []
    for seed, category in ((42, 0), (43, 1)):
        for value in (-1, 0, 1):
            records.append({"seed": seed, "baseline_category": category, "sweep": "c1",
                            "value": value, "porosity_density": 0.5 - 0.1 * value,
                            "dominant_tangent_angle_deg": None})
    effects, summary = summarize_effects(records)
    assert len(effects) == 2
    pooled = next(r for r in summary if r["category"] == "all")
    assert pooled["n_sweeps"] == 2
    assert pooled["range_mean"] == pytest.approx(0.2)
    assert pooled["endpoint_change_mean"] == pytest.approx(-0.2)
    assert pooled["pearson_r_mean"] == pytest.approx(-1)
    assert pooled["monotonic_fraction"] == 1


def test_code_meaning_orientation_wraps_at_180():
    from scripts.find_c_meaning import summarize_effects
    rows = [{"seed": 42, "baseline_category": 0, "sweep": "c1", "value": v,
             "dominant_tangent_angle_deg": angle}
            for v, angle in zip((-1, 0, 1), (175, 0, 5))]
    effects, _ = summarize_effects(rows)
    assert effects[0]["range"] == pytest.approx(10)
