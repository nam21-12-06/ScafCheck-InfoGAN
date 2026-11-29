"""Defines the image-based compliance surrogate."""

from __future__ import annotations
import torch
import torch.nn as nn


class FEMSurrogate(nn.Module):


    def __init__(self, in_channels: int = 1, base_ch: int = 16, n_factors: int = 3) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.base_ch = base_ch
        self.n_factors = int(n_factors)
        self.feat_dim = base_ch * 4


        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch, base_ch * 2, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_ch * 2, self.feat_dim, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
        )


        total_dim = self.feat_dim + self.n_factors
        if self.n_factors > 0:
            self.compliance_head = nn.Sequential(
                nn.Linear(total_dim, 32), nn.ReLU(inplace=True),
                nn.Linear(32, 16), nn.ReLU(inplace=True),
                nn.Linear(16, 1),
            )
            self.perm_head = nn.Sequential(
                nn.Linear(total_dim, 32), nn.ReLU(inplace=True),
                nn.Linear(32, 1),
            )
        else:
            self.head = nn.Sequential(
                nn.Linear(total_dim, 32), nn.ReLU(inplace=True),
                nn.Linear(32, 2),
            )

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:


        return self.backbone(x)

    def forward(self, x: torch.Tensor, factors: torch.Tensor | None = None) -> torch.Tensor:


        feat = self.extract_features(x)
        if self.n_factors > 0:
            if factors is None:
                factors = torch.zeros(x.size(0), self.n_factors, device=x.device, dtype=x.dtype)
            elif factors.dim() == 1:
                factors = factors.unsqueeze(0).expand(x.size(0), -1)
            factors = factors.to(feat.dtype)
            feat_fac = torch.cat([feat, factors], dim=1)
            comp = self.compliance_head(feat_fac).squeeze(-1)
            perm = self.perm_head(feat_fac).squeeze(-1)
            return torch.stack([comp, perm], dim=1)

        return self.head(feat)


def proxy_targets(rho: torch.Tensor) -> torch.Tensor:


    if rho.dim() != 4:
        raise ValueError(f"Input data must have 4 dimensions (B, 1, H, W), got shape: {rho.shape}")
    stiffness_proxy = rho.mean(dim=[1, 2, 3])
    permeability_proxy = (1.0 - rho).mean(dim=[1, 2, 3])
    return torch.stack([stiffness_proxy, permeability_proxy], dim=1)