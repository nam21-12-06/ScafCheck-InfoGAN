"""Defines the image discriminator and feature extractor."""

from typing import Tuple
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm as _sn

def _conv_block(in_ch: int, out_ch: int, kernel: int = 4, stride: int = 2,
                padding: int = 1, sn: bool = True, norm: bool = True) -> nn.Sequential:
    conv = nn.Conv2d(in_ch, out_ch, kernel_size=kernel, stride=stride, padding=padding, bias=not norm)
    if sn:
        conv = _sn(conv)
    layers = [conv]
    if norm:
        layers.append(nn.InstanceNorm2d(out_ch, affine=True))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)

class Discriminator(nn.Module):


    def __init__(
        self,
        in_channels: int = 1,
        base_ch: int = 64,
        n_layers: int = 4,
        use_spectral_norm: bool = True,
        minibatch_stddev: bool = True,
    ):
        super().__init__()
        self.use_minibatch_stddev = minibatch_stddev

        blocks = [_conv_block(in_channels, base_ch, sn=use_spectral_norm, norm=False)]
        cur_ch = base_ch
        for i in range(1, n_layers):
            next_ch = min(cur_ch * 2, base_ch * 8)
            blocks.append(_conv_block(cur_ch, next_ch, sn=use_spectral_norm, norm=True))
            cur_ch = next_ch

        self.features = nn.Sequential(*blocks)


        final_in = cur_ch + (1 if minibatch_stddev else 0)
        final = nn.Conv2d(final_in, 1, kernel_size=4, stride=1, padding=1, bias=True)
        if use_spectral_norm:
            final = _sn(final)

        self.classifier = final
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @staticmethod
    def _minibatch_stddev_channel(f: torch.Tensor) -> torch.Tensor:

        if f.size(0) < 2:
            return torch.zeros(f.size(0), 1, f.size(2), f.size(3), device=f.device)
        std = f.std(dim=0, unbiased=False)
        val = std.mean()
        return val.expand(f.size(0), 1, f.size(2), f.size(3))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        f = self.features(x)
        if self.use_minibatch_stddev:
            std_ch = self._minibatch_stddev_channel(f)
            logits = self.classifier(torch.cat([f, std_ch], dim=1))
        else:
            logits = self.classifier(f)
        return logits, f
