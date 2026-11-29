"""Tests week3 discriminator behavior."""

import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.models.discriminator import Discriminator

def test_T01_discriminator_forward_shape():

    netD = Discriminator(
        in_channels=1,
        base_ch=32,
        n_layers=4,
        use_spectral_norm=True,
        minibatch_stddev=True
    )
    B = 2

    x = torch.randn(B, 1, 256, 256)

    logits, feat = netD(x)


    assert logits.shape == (B, 1, 15, 15)


    assert feat.shape == (B, 256, 16, 16)

def test_T02_minibatch_stddev_single_sample():

    netD = Discriminator(base_ch=16, minibatch_stddev=True)
    x = torch.randn(1, 1, 256, 256)


    logits, _ = netD(x)
    assert logits.shape == (1, 1, 15, 15)

def test_T03_spectral_norm_applied():

    netD = Discriminator(base_ch=16, use_spectral_norm=True)


    first_conv = netD.features[0][0]


    has_sn = hasattr(first_conv, 'weight_u') or hasattr(first_conv, 'weight_v') or hasattr(first_conv, 'weight_orig')
    assert has_sn, "Spectral normalization is not applied to the first Conv2d layer"
