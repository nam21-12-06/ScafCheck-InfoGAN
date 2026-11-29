"""Defines the latent-code recovery network."""

from __future__ import annotations

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(
        self,
        in_features: int = 256,
        c_cat: int = 3,
        c_cont: int = 3,
        hidden_ch: int = 128,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.c_cat = int(c_cat)
        self.c_cont = int(c_cont)
        self.hidden_ch = int(hidden_ch)

        self.spatial = nn.Sequential(
            nn.Conv2d(self.in_features, self.hidden_ch, kernel_size=1, bias=False),
            nn.InstanceNorm2d(self.hidden_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(self.hidden_ch, self.hidden_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(self.hidden_ch, affine=True),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        post_dim = self.hidden_ch * 2
        self.mlp = nn.Sequential(
            nn.Linear(post_dim, self.hidden_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(self.hidden_ch, self.hidden_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )

        self.fallback_linear = nn.Linear(self.in_features, post_dim)

        self.cat_head = nn.Linear(self.hidden_ch, self.c_cat) if self.c_cat > 0 else None
        self.cont_mu = nn.Linear(self.hidden_ch, self.c_cont) if self.c_cont > 0 else None
        self.cont_logvar = nn.Linear(self.hidden_ch, self.c_cont) if self.c_cont > 0 else None

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.normal_(m.weight, mean=1.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features: torch.Tensor):
        if features.dim() == 4:
            h_spatial = self.spatial(features)
            avg = self.avg_pool(h_spatial).flatten(1)
            mx = self.max_pool(h_spatial).flatten(1)
            pooled = torch.cat([avg, mx], dim=1)
        else:
            pooled = self.fallback_linear(features.flatten(1))

        h = self.mlp(pooled)

        cat_logits = self.cat_head(h) if self.cat_head is not None else None
        cont_mu = torch.tanh(self.cont_mu(h)) if self.cont_mu is not None else None
        cont_logvar = (
            torch.clamp(self.cont_logvar(h), min=-10.0, max=10.0)
            if self.cont_logvar is not None
            else None
        )

        return cat_logits, cont_mu, cont_logvar
