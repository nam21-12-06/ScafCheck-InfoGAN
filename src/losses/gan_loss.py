"""Defines adversarial hinge losses."""

import torch
import torch.nn.functional as formulation

def hinge_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:


    d_loss_real = formulation.relu(1.0 - d_real)
    d_loss_fake = formulation.relu(1.0 + d_fake)

    return (d_loss_real + d_loss_fake).mean()

def hinge_g_loss(d_fake: torch.Tensor) -> torch.Tensor:


    return -d_fake.mean()

