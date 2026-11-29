"""Tests week1 data behavior."""

import csv
import math
import sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pytest
import torch
from PIL import Image

from src.data.augment import _rand_brightness, _rand_cutout, _rand_translation, diff_augment
from src.data.dataset import BoneScaffoldDataset, build_dataloader

CSV_PATH = ROOT / "data" / "canonical_dataset" / "labels_kc.csv"
IMAGE_DIR = ROOT / "data" / "canonical_dataset" / "images"

pytestmark = pytest.mark.skipif(
    not CSV_PATH.exists() or not IMAGE_DIR.exists(),
    reason="Canonical dataset not found in data/canonical_dataset/.",
)


class TestDatasetLoad:

    def test_T01_total_samples_100(self):
        ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="all", augment=False)
        assert len(ds) == 100, f"Expected 100 samples, got {len(ds)}"

    def test_T02_compliance_log_scale(self):
        ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="all", augment=False)
        comp_logs = [ds[i]["compliance_log"].item() for i in range(len(ds))]
        assert all(9.0 <= v <= 12.0 for v in comp_logs), (
            f"compliance_log out of range: min={min(comp_logs):.3f}, max={max(comp_logs):.3f}"
        )
        assert max(comp_logs) - min(comp_logs) > 0.5, "compliance_log shows no variation"

    def test_T02_compliance_log_formula(self):
        with open(CSV_PATH, newline="", encoding="utf-8") as f:
            first_row = next(csv.DictReader(f))
        expected = -math.log10(float(first_row["compliance"]))

        ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="all", augment=False)
        for i in range(len(ds)):
            if ds.samples[i][1]["image_id"] == first_row["image_id"]:
                actual = ds[i]["compliance_log"].item()
                assert abs(actual - expected) < 1e-5, (
                    f"compliance_log mismatch: expected {expected:.6f}, got {actual:.6f}"
                )
                break

    def test_T03_permeability_kc_varies(self):
        ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="all", augment=False)
        perms = [ds[i]["permeability_kc"].item() for i in range(len(ds))]
        assert max(perms) - min(perms) > 10.0, (
            f"permeability_kc shows insufficient variation: min={min(perms):.2f}, max={max(perms):.2f}"
        )
        assert min(perms) > 50, "permeability_kc is unexpectedly small"
        assert max(perms) < 50000, "permeability_kc is unexpectedly large"

    def test_T04_train_val_split_sizes(self):
        train_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", val_frac=0.2, seed=42)
        val_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", val_frac=0.2, seed=42)
        assert len(train_ds) == 80, f"Train size: expected 80, got {len(train_ds)}"
        assert len(val_ds) == 20, f"Val size: expected 20, got {len(val_ds)}"

    def test_T04_split_sizes_sum_to_total(self):
        train_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", val_frac=0.2, seed=42)
        val_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", val_frac=0.2, seed=42)
        assert len(train_ds) + len(val_ds) == 100

    def test_T05_no_data_leakage(self):
        train_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", val_frac=0.2, seed=42)
        val_ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", val_frac=0.2, seed=42)
        train_ids = {s[1]["image_id"] for s in train_ds.samples}
        val_ids = {s[1]["image_id"] for s in val_ds.samples}
        overlap = train_ids & val_ids
        assert len(overlap) == 0, f"Data leakage! {len(overlap)} images in both splits: {overlap}"

    def test_T05_split_reproducible(self):
        ds1 = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", seed=42)
        ds2 = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", seed=42)
        ids1 = [s[1]["image_id"] for s in ds1.samples]
        ids2 = [s[1]["image_id"] for s in ds2.samples]
        assert ids1 == ids2, "Split is not deterministic for identical seeds"

    def test_T05_different_seeds_give_different_splits(self):
        ds1 = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", seed=42)
        ds2 = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", seed=99)
        ids1 = {s[1]["image_id"] for s in ds1.samples}
        ids2 = {s[1]["image_id"] for s in ds2.samples}
        assert ids1 != ids2, "Different seeds produced identical splits"


class TestGetItem:

    @pytest.fixture
    def train_ds(self):
        return BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="train", augment=True, seed=42)

    @pytest.fixture
    def val_ds(self):
        return BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="val", augment=False, seed=42)

    def test_T06_image_shape(self, train_ds):
        sample = train_ds[0]
        img = sample["image"]
        assert img.shape == (1, 128, 128), f"Expected (1,128,128), got {img.shape}"

    def test_T06_image_dtype_float32(self, train_ds):
        sample = train_ds[0]
        assert sample["image"].dtype == torch.float32

    def test_T07_image_range_minus1_to_1(self, train_ds):
        for i in range(0, len(train_ds), 10):
            img = train_ds[i]["image"]
            assert img.min() >= -1.0 - 1e-5, f"Image[{i}] min = {img.min():.4f} < -1"
            assert img.max() <= 1.0 + 1e-5, f"Image[{i}] max = {img.max():.4f} > 1"

    def test_T14_pixel_convention_white_is_solid(self, val_ds):
        img_path, _ = val_ds.samples[0]
        with Image.open(img_path) as im:
            im_l = im.convert("L")
            if im_l.size != (val_ds.image_size, val_ds.image_size):
                im_l = im_l.resize((val_ds.image_size, val_ds.image_size), Image.Resampling.BILINEAR)
            raw = np.asarray(im_l, dtype=np.float32) / 255.0
        raw_mean = raw.mean()

        tensor = val_ds[0]["image"]
        rho = (tensor[0].numpy() + 1.0) / 2.0
        expected_rho_mean = raw_mean
        actual_rho_mean = rho.mean()
        assert abs(actual_rho_mean - expected_rho_mean) < 0.05, (
            f"Pixel convention mismatch: raw_mean={raw_mean:.3f}, "
            f"expected_rho={expected_rho_mean:.3f}, actual_rho={actual_rho_mean:.3f}"
        )

    def test_T08_flip_augmentation_is_stochastic(self, train_ds):
        torch.manual_seed(0)
        np.random.seed(0)
        results = [train_ds[0]["image"].numpy() for _ in range(20)]
        unique = set(r.tobytes() for r in results)
        assert len(unique) > 1, "Flip augmentation is inactive across repeated reads"

    def test_T09_val_no_augmentation(self, val_ds):
        results = [val_ds[0]["image"].numpy() for _ in range(5)]
        for r in results[1:]:
            np.testing.assert_array_equal(
                results[0], r,
                err_msg="Validation set applies stochastic augmentation",
            )

    def test_T06_labels_are_float_tensors(self, train_ds):
        sample = train_ds[0]
        for key in ["compliance_log", "permeability_kc", "porosity", "volume_fraction", "load_angle"]:
            assert key in sample, f"Missing key: {key}"
            val = sample[key]
            assert isinstance(val, torch.Tensor), f"{key} must be a tensor"
            assert val.dtype == torch.float32, f"{key} must be float32"
            assert val.shape == torch.Size([]), f"{key} must be scalar (shape=[])"

    def test_image_id_is_string(self, train_ds):
        sample = train_ds[0]
        assert isinstance(sample["image_id"], str)
        assert sample["image_id"].endswith(".png")


class TestDataLoader:

    def test_T06_batch_shape(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=8, split="train")
        batch = next(iter(loader))
        img = batch["image"]
        assert img.shape == (8, 1, 128, 128), f"Expected (8,1,128,128), got {img.shape}"

    def test_T06_val_loader_no_drop_last(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=8, split="val")
        total = sum(batch["image"].shape[0] for batch in loader)
        assert total == 20, f"Val loader returned {total} samples, expected 20"

    def test_T06_train_loader_shuffles(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=80, split="train")
        batch1_ids = next(iter(loader))["image_id"]
        batch2_ids = next(iter(loader))["image_id"]
        assert list(batch1_ids) != list(batch2_ids), "Train loader did not shuffle across epochs"

    def test_compliance_log_batch_range(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=16, split="train")
        batch = next(iter(loader))
        comp = batch["compliance_log"]
        assert comp.min() >= 9.0, f"compliance_log batch min = {comp.min():.3f}"
        assert comp.max() <= 12.0, f"compliance_log batch max = {comp.max():.3f}"


class TestDiffAugment:

    @pytest.fixture
    def sample_batch(self):
        torch.manual_seed(0)
        return torch.rand(4, 1, 128, 128) * 2 - 1

    def test_T10_output_shape_preserved(self, sample_batch):
        out = diff_augment(sample_batch, policy="color,translation,cutout")
        assert out.shape == sample_batch.shape, f"Shape changed: {sample_batch.shape} -> {out.shape}"

    def test_T10_empty_policy_passthrough(self, sample_batch):
        out = diff_augment(sample_batch, policy="")
        torch.testing.assert_close(out, sample_batch)

    def test_T11_brightness_changes_mean(self, sample_batch):
        torch.manual_seed(42)
        out = _rand_brightness(sample_batch, mag=0.3)
        assert out.shape == sample_batch.shape
        assert not torch.allclose(out.mean(), sample_batch.mean()), "Brightness augmentation did not alter mean"

    def test_T11_brightness_per_image(self, sample_batch):
        torch.manual_seed(7)
        out = _rand_brightness(sample_batch, mag=0.5)
        deltas = (out - sample_batch).mean(dim=[1, 2, 3])
        assert deltas.std() > 1e-5, "Brightness shift is identical across batch items"

    def test_T12_translation_shape(self, sample_batch):
        out = _rand_translation(sample_batch, ratio=0.125)
        assert out.shape == sample_batch.shape

    def test_T12_translation_content_changed(self, sample_batch):
        torch.manual_seed(1)
        out = _rand_translation(sample_batch, ratio=0.2)
        assert not torch.allclose(out, sample_batch), "Translation did not alter image content"

    def test_T13_cutout_creates_zeros(self, sample_batch):
        ones = torch.ones(4, 1, 128, 128)
        out = _rand_cutout(ones, ratio=0.5)
        assert out.min() == 0.0, f"Cutout did not zero out a region: min={out.min()}"
        assert out.max() == 1.0, "Cutout zeroed out the entire image"

    def test_T13_cutout_shape_preserved(self, sample_batch):
        out = _rand_cutout(sample_batch, ratio=0.5)
        assert out.shape == sample_batch.shape

    def test_T10_full_policy_works(self, sample_batch):
        out = diff_augment(sample_batch, policy="color,translation,cutout")
        assert out.shape == sample_batch.shape

    def test_T10_works_on_cuda_if_available(self, sample_batch):
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        batch_cuda = sample_batch.cuda()
        out = diff_augment(batch_cuda, policy="color,translation,cutout")
        assert out.device == batch_cuda.device


class TestIntegration:

    def test_full_pipeline_train_loader(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=8, split="train")
        batch = next(iter(loader))
        imgs = batch["image"]
        augmented = diff_augment(imgs, policy="color,translation,cutout")
        assert augmented.shape == (8, 1, 128, 128)
        assert augmented.dtype == torch.float32

    def test_full_pipeline_two_epochs_differ(self):
        loader = build_dataloader(CSV_PATH, IMAGE_DIR, batch_size=80, split="train")
        epoch1_ids = [iid for batch in loader for iid in batch["image_id"]]
        epoch2_ids = [iid for batch in loader for iid in batch["image_id"]]
        assert epoch1_ids != epoch2_ids, "Two epochs produced identical sample order"

    def test_compliance_log_is_positive(self):
        ds = BoneScaffoldDataset(CSV_PATH, IMAGE_DIR, split="all", augment=False)
        for i in range(len(ds)):
            val = ds[i]["compliance_log"].item()
            assert val > 0, f"compliance_log[{i}] = {val} <= 0"
