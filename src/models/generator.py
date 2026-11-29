"""Defines the FiLM-conditioned scaffold generator."""

import math
from typing import Tuple

import torch
import torch.nn as nn

def _norm(out_ch: int, num_groups: int = 8) -> nn.Module:

    g = min(num_groups, out_ch)
    while out_ch % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(num_groups=g, num_channels=out_ch, affine=True)

class Generator(nn.Module):


    def __init__(
        self,
        z_dim: int = 64,
        c_cat: int = 3,
        c_cont: int = 3,
        image_size: int = 256,
        base_ch: int = 64,
        out_channels: int = 1,
        code_embed_dim: int = 32,
    ):
        super().__init__()
        self.z_dim = int(z_dim)
        self.c_cat = int(c_cat)
        self.c_cont = int(c_cont)
        self.image_size = int(image_size)
        self.code_embed_dim = int(code_embed_dim)


        code_in = self.c_cat + self.c_cont
        self.code_mlp = nn.Sequential(
            nn.Linear(code_in, max(64, self.code_embed_dim * 2)),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(max(64, self.code_embed_dim * 2), self.code_embed_dim),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.in_dim = self.z_dim + self.code_embed_dim

        n_blocks = int(math.log2(image_size)) - 2
        max_ch = base_ch * (2 ** (n_blocks - 1))


        trunk = []
        in_ch = self.in_dim
        out_ch = max_ch
        trunk.append((
            nn.ConvTranspose2d(in_ch, out_ch, kernel_size=4, stride=1, padding=0, bias=False),
            _norm(out_ch), out_ch,
        ))

        cur_ch = max_ch
        for i in range(n_blocks - 1):
            next_ch = max(base_ch, cur_ch // 2)
            trunk.append((
                nn.ConvTranspose2d(cur_ch, next_ch, kernel_size=4, stride=2, padding=1, bias=False),
                _norm(next_ch), next_ch,
            ))
            cur_ch = next_ch

        self.blocks = nn.ModuleList(
            [nn.Sequential(conv_m, norm_m) for conv_m, norm_m, _oc in trunk]
        )

        self.film = nn.ModuleList(
            [nn.Linear(self.code_embed_dim, 2 * oc) for _c, _n, oc in trunk]
        )

        self.head = nn.Sequential(
            nn.ConvTranspose2d(cur_ch, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.Tanh(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.ConvTranspose2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.GroupNorm):
                if m.weight is not None:
                    nn.init.normal_(m.weight, mean=1.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)


        for lin in self.film:
            nn.init.normal_(lin.weight, mean=0.0, std=0.01)
            nn.init.zeros_(lin.bias)

    def sample_codes(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        z = torch.randn(batch_size, self.z_dim, device=device)

        cat_idx = torch.randint(0, self.c_cat, (batch_size,), device=device)
        c_cat_oh = torch.zeros(batch_size, self.c_cat, device=device)
        c_cat_oh.scatter_(1, cat_idx.unsqueeze(1), 1.0)

        c_cont = (torch.rand(batch_size, self.c_cont, device=device) * 2.0) - 1.0

        return z, cat_idx, c_cat_oh, c_cont

    def forward(self, z: torch.Tensor, c_cat_oh: torch.Tensor, c_cont: torch.Tensor) -> torch.Tensor:

        code_raw = torch.cat([c_cat_oh, c_cont], dim=1)
        code_embed = self.code_mlp(code_raw)

        inp = torch.cat([z, code_embed], dim=1).unsqueeze(-1).unsqueeze(-1)

        h = inp
        for block, film in zip(self.blocks, self.film):
            h = block(h)
            gamma, beta = film(code_embed).chunk(2, dim=1)

            h = h * (1.0 + gamma.unsqueeze(-1).unsqueeze(-1)) + beta.unsqueeze(-1).unsqueeze(-1)
            h = torch.relu(h)

        return self.head(h)
