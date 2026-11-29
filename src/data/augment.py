"""Applies differentiable image augmentation during GAN training."""

import torch
import torch.nn.functional as F


def diff_augment(x: torch.Tensor, policy: str = "color,translation,cutout") -> torch.Tensor:


    _FNS = {
        "color":       _rand_brightness,
        "translation": _rand_translation,
        "cutout":      _rand_cutout,
    }
    for p in policy.split(","):
        p = p.strip()
        if p in _FNS:
            x = _FNS[p](x)
    return x

def _rand_brightness(x: torch.Tensor, mag: float = 0.2) -> torch.Tensor:


    delta = (
        torch.rand(x.size(0), 1, 1, 1, device=x.device, dtype=x.dtype) - 0.5
    ) * 2 * mag
    return x + delta


def _rand_translation(x: torch.Tensor, ratio: float = 0.125) -> torch.Tensor:


    b, c, h, w = x.shape
    sh = int(h * ratio)
    sw = int(w * ratio)
    if sh == 0 and sw == 0:
        return x

    x_pad = F.pad(x, (sw, sw, sh, sh), mode="reflect")
    ty = torch.randint(0, 2 * sh + 1, (b,), device=x.device)
    tx = torch.randint(0, 2 * sw + 1, (b,), device=x.device)
    out = torch.empty_like(x)
    for i in range(b):
        out[i] = x_pad[i, :, ty[i]: ty[i] + h, tx[i]: tx[i] + w]
    return out


def _rand_cutout(x: torch.Tensor, ratio: float = 0.5) -> torch.Tensor:


    b, c, h, w = x.shape
    ch = int(h * ratio / 2)
    cw = int(w * ratio / 2)
    if ch == 0 or cw == 0:
        return x

    cy = torch.randint(0, h, (b,), device=x.device)
    cx = torch.randint(0, w, (b,), device=x.device)
    mask = torch.ones((b, 1, h, w), device=x.device, dtype=x.dtype)
    for i in range(b):
        y0 = max(int(cy[i].item()) - ch, 0)
        y1 = min(int(cy[i].item()) + ch, h)
        x0 = max(int(cx[i].item()) - cw, 0)
        x1 = min(int(cx[i].item()) + cw, w)
        mask[i, :, y0:y1, x0:x1] = 0.0
    return x * mask