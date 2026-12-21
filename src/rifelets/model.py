"""Pure-PyTorch float32 RIFE 4.26 inference for CUDA, MPS and CPU."""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn.functional as F

from ._weights import load_weights

# Cached coordinate grids in float32, keyed by (device, height, width).
_GRID_CACHE = {}


def _resize(src: torch.Tensor, h: int, w: int) -> torch.Tensor:
    if src.shape[2] == h and src.shape[3] == w:
        return src
    return F.interpolate(src, size=(h, w), mode="bilinear", align_corners=False)


def _resize_into(src: torch.Tensor, out: torch.Tensor) -> None:
    h, w = out.shape[2], out.shape[3]
    if src.shape[2] == h and src.shape[3] == w:
        out.copy_(src)
    else:
        torch.ops.aten.upsample_bilinear2d.out(
            src, [h, w], False, None, None, out=out)


def _get_grid(device: torch.device, h: int, w: int):
    key = (device, h, w)
    item = _GRID_CACHE.get(key)
    if item is None:
        base = torch.empty((1, h, w, 2), device=device, dtype=torch.float32)
        gx = torch.linspace(-1.0, 1.0, w, device=device)
        gy = torch.linspace(-1.0, 1.0, h, device=device)
        base[..., 0].copy_(gx.view(1, 1, w))
        base[..., 1].copy_(gy.view(1, h, 1))
        sx = 2.0 / (w - 1) if w > 1 else 0.0
        sy = 2.0 / (h - 1) if h > 1 else 0.0
        scale = torch.tensor((sx, sy), device=device)
        item = (base, scale)
        _GRID_CACHE[key] = item
    return item


def _make_grid(flow: torch.Tensor) -> torch.Tensor:
    """Build a pair of sampling grids from flow (1,4,h,w).

    Returns a (2,h,w,2) grid: batch 0 encodes flow[:, :2] for img0/f0 and
    batch 1 encodes flow[:, 2:4] for img1/f1.
    """
    _, _, h, w = flow.shape
    base, scale = _get_grid(flow.device, h, w)
    groups = flow.reshape(2, 2, h, w).permute(0, 2, 3, 1)
    return torch.addcmul(base, groups, scale)


def _warp(src: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Bilinear backward warp with a prebuilt float32 grid."""
    return F.grid_sample(src, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


class RIFENet:
    """Weight-compatible RIFE 4.26 inference engine in pure PyTorch (fp32)."""

    def __init__(self, device="cpu", scale: float = 1.0,
                 verbose: bool = False):
        self.device = torch.device(device)
        mw = load_weights(self.device, scale)
        self.scales = mw.scales
        self.e_w0, self.e_b0 = mw.e_w0, mw.e_b0
        self.e_w1, self.e_b1 = mw.e_w1, mw.e_b1
        self.e_w2, self.e_b2 = mw.e_w2, mw.e_b2
        self.e_w3, self.e_b3 = mw.e_w3, mw.e_b3
        self.blocks = mw.blocks
        if verbose:
            print(f"RIFENet loaded 5 blocks, scales={self.scales}, "
                  f"dtype=float32")

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        x = F.conv2d(x, self.e_w0, self.e_b0,
                     stride=2, padding=1)
        F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, self.e_w1, self.e_b1,
                     stride=1, padding=1)
        F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, self.e_w2, self.e_b2,
                     stride=1, padding=1)
        F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, self.e_w3, self.e_b3,
                     stride=1, padding=1)
        return F.pixel_shuffle(x, 2)

    def _run_block(self, i: int, inp: torch.Tensor) -> torch.Tensor:
        blk = self.blocks[i]
        x = F.conv2d(inp, blk.w0, None, stride=2, padding=1)
        F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, blk.w1, blk.b1, stride=2, padding=1)
        F.leaky_relu_(x, 0.2)
        for r in range(8):
            y = F.conv2d(x, blk.res_w[r], blk.res_b[r],
                         stride=1, padding=1)
            y.add_(x)
            F.leaky_relu_(y, 0.2)
            x = y
        x = F.conv2d(x, blk.last_w, blk.last_b,
                     stride=1, padding=1)
        return F.pixel_shuffle(x, 4)

    def forward(self, img0: torch.Tensor, img1: torch.Tensor,
                timestep: float = 0.5,
                out: Optional[torch.Tensor] = None) -> torch.Tensor:
        n, _, h, w = img0.shape
        scales = self.scales
        max_s = scales[0]
        assert n == 1, "batch size 1 only"
        assert h % (4 * max_s) == 0 and w % (4 * max_s) == 0, \
            (h, w, scales)
        assert img0.dtype == torch.float32 and img1.dtype == torch.float32, \
            "RIFENet requires float32 inputs"

        imgs = torch.cat([img0, img1], dim=0)
        feats = self._encode(imgs)
        flow = None
        prev_mf = None

        for i in range(5):
            s = scales[i]
            ht, wt = h // s, w // s
            blk_in = self.blocks[i].w0.shape[1]
            inp = torch.empty((n, blk_in, ht, wt),
                              device=img0.device, dtype=torch.float32)
            if i == 0:
                _resize_into(imgs, inp[:, 0:6].view(2, 3, ht, wt))
                _resize_into(feats, inp[:, 6:14].view(2, 4, ht, wt))
                off = 14
            else:
                grid = _make_grid(flow)
                warped_im = _warp(imgs, grid)
                warped_ft = _warp(feats, grid)
                _resize_into(warped_im, inp[:, 0:6].view(2, 3, ht, wt))
                _resize_into(warped_ft, inp[:, 6:14].view(2, 4, ht, wt))
                _resize_into(prev_mf, inp[:, 14:23])
                _resize_into(flow, inp[:, 23:27])
                if s != 1:
                    inp[:, 23:27].div_(s)
                if i == 4:
                    feats = None
                prev_mf = None
                off = 27
            inp[:, off].fill_(timestep)
            inp[:, off + 1].fill_(1.0)
            if off + 2 < blk_in:
                inp[:, off + 2:].zero_()
            ps = self._run_block(i, inp)
            del inp

            flow_low = ps[:, :4]
            if i < 4:
                upd = _resize(flow_low, h, w)
                flow = upd if i == 0 else flow.add_(upd)
                prev_mf = ps[:, 4:13]
            else:
                mask_low = ps[:, 4:5]
                upd = _resize(flow_low, h, w)
                flow.add_(upd)
                mask = mask_low if s == 1 else _resize(mask_low, h, w)
                grid = _make_grid(flow)
                warped = _warp(imgs, grid)
                w0, w1 = warped[:1], warped[1:]
                maskf = torch.sigmoid(mask)
                w0.sub_(w1)
                w1.addcmul_(w0, maskf)
                result = w1

        if out is not None:
            out[:, :, :h, :w].copy_(result)
            return out
        return result
