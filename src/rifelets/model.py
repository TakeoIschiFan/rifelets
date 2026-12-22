"""Pure-PyTorch float32 RIFE 4.26 inference for CUDA, MPS and CPU."""
from __future__ import annotations
from typing import Optional

import torch
import torch.nn.functional as F

from ._weights import load_weights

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
        base = torch.empty((1, 2, h, w), device=device, dtype=torch.float32)
        gx = torch.linspace(-1.0, 1.0, w, device=device)
        gy = torch.linspace(-1.0, 1.0, h, device=device)
        base[0, 0].copy_(gx.view(1, w))
        base[0, 1].copy_(gy.view(h, 1))
        sx = 2.0 / (w - 1) if w > 1 else 0.0
        sy = 2.0 / (h - 1) if h > 1 else 0.0
        scale = torch.tensor((sx, sy), device=device).view(1, 2, 1, 1)
        item = (base, scale)
        _GRID_CACHE[key] = item
    return item


_FLOW_AUX_CACHE = {}


def _get_flow_aux(device: torch.device, h: int, w: int, s: int):
    key = (device, h, w, s)
    item = _FLOW_AUX_CACHE.get(key)
    if item is None:
        base, scale = _get_grid(device, h, w)
        inv = 1.0 / scale
        if s == 1:
            neg_base_scaled = (-base * inv).contiguous()
            item = (neg_base_scaled, inv, 0, 0)
        else:
            lo, hi = s // 2 - 1, s // 2
            k = inv / s
            base_avg = (base[:, :, lo::s, lo::s] +
                        base[:, :, lo::s, hi::s] +
                        base[:, :, hi::s, lo::s] +
                        base[:, :, hi::s, hi::s]).mul_(0.25)
            neg_base_scaled = (-base_avg * k).contiguous()
            item = (neg_base_scaled, k, lo, hi)
        _FLOW_AUX_CACHE[key] = item
    return item


def _flow_from_grid_down(grid: torch.Tensor, s: int,
                         out: torch.Tensor) -> None:
    h, w = grid.shape[2], grid.shape[3]
    ht, wt = out.shape[2], out.shape[3]
    neg_base_scaled, k, lo, hi = _get_flow_aux(grid.device, h, w, s)
    out4 = out.view(2, 2, ht, wt)
    if s == 2:
        avg = F.avg_pool2d(grid, 2, 2)
    else:
        avg = grid.view(2, 2, ht, s, wt, s)[
            :, :, :, lo:hi + 1, :, lo:hi + 1].mean(dim=(3, 5))
    torch.addcmul(neg_base_scaled, avg, k, out=out4)


def _flow_from_grid_full(grid: torch.Tensor, out: torch.Tensor) -> None:
    h, w = grid.shape[2], grid.shape[3]
    neg_base_scaled, inv, _, _ = _get_flow_aux(grid.device, h, w, 1)
    torch.addcmul(neg_base_scaled, grid, inv, out=out.view(2, 2, h, w))


def _flow_from_grid_chunks(grid_cat: torch.Tensor, s: int, h: int, w: int,
                           ht: int, wt: int, out: torch.Tensor) -> None:
    neg_base_scaled, k, _, _ = _get_flow_aux(grid_cat.device, h, w, s)
    avg = grid_cat.view(2, ht, 4, wt, 2).mean(dim=2)
    torch.addcmul(neg_base_scaled, avg.permute(0, 3, 1, 2), k,
                  out=out.view(2, 2, ht, wt))


def _warp(src: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    return F.grid_sample(src, grid, mode="bilinear",
                         padding_mode="border", align_corners=True)


def _warp_into(src: torch.Tensor, grid: torch.Tensor,
               out: torch.Tensor) -> None:
    torch.ops.aten.grid_sampler_2d.out(src, grid, 0, 1, True, out=out)


def _grid_chunks(grid: torch.Tensor, s: int, lo: int, hi: int,
                 ht: int, wt: int) -> torch.Tensor:
    g = grid.view(2, 2, ht, s, wt, s)[
        :, :, :, lo:hi + 1, :, lo:hi + 1]
    return g.permute(0, 2, 3, 5, 4, 1).contiguous().view(2, ht, 4 * wt, 2)


def _warp_chunks_into(src: torch.Tensor, grid_cat: torch.Tensor,
                      ht: int, wt: int, out: torch.Tensor) -> None:
    y = F.grid_sample(src, grid_cat, mode="bilinear",
                      padding_mode="border", align_corners=True)
    torch.mean(y.view(2, src.shape[1], ht, 4, wt), dim=3, out=out)


class RIFENet:
    """Weight-compatible RIFE 4.26 inference engine in pure PyTorch (fp32)."""

    def __init__(self, device="cpu", scale: float = 1.0,
                 verbose: bool = False):
        self.device = torch.device(device)
        mw = load_weights(self.device, scale)
        self.scales = mw.scales
        self.e_w0, self.e_w1, self.e_w2, self.e_w3 = (
            mw.e_w0, mw.e_w1, mw.e_w2, mw.e_w3)
        self.blocks = mw.blocks
        self._w0_base = []
        self._w0_ts = []
        self._w0_const = []
        self._w0_cache = [{} for _ in range(5)]
        for blk in self.blocks:
            w0 = blk.w0
            self._w0_base.append(w0[:, :-2].contiguous())
            self._w0_ts.append(w0[:, -2:-1].contiguous())
            self._w0_const.append(w0[:, -1:].contiguous())

    def _encode(self, src: torch.Tensor) -> torch.Tensor:
        x = F.conv2d(src, self.e_w0, None, stride=2, padding=1)
        F.leaky_relu_(x[:, :16], 0.2)
        x = F.conv2d(x, self.e_w1, None, stride=1, padding=1)
        F.leaky_relu_(x[:, :16], 0.2)
        x = F.conv2d(x, self.e_w2, None, stride=1, padding=1)
        F.leaky_relu_(x[:, :16], 0.2)
        x = F.conv2d(x, self.e_w3, None, stride=1, padding=1)
        return F.pixel_shuffle(x, 2)

    def _w0_for(self, i: int, timestep: float) -> torch.Tensor:
        cache = self._w0_cache[i]
        key = float(timestep)
        w = cache.get(key)
        if w is None:
            w = torch.cat(
                (self._w0_base[i],
                 self._w0_const[i] + self._w0_ts[i] * key), dim=1)
            if len(cache) >= 32:
                cache.clear()
            cache[key] = w
        return w

    def _run_block(self, i: int, inp, w0) -> torch.Tensor:
        blk = self.blocks[i]
        x = F.conv2d(inp, w0, None, stride=2, padding=1)
        F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, blk.w1, blk.b1, stride=2, padding=1)
        F.leaky_relu_(x, 0.2)
        for r in range(8):
            x = F.conv2d(x, blk.res_w[r], blk.res_b[r],
                         stride=1, padding=1)
            F.leaky_relu_(x, 0.2)
        x = F.conv2d(x, blk.last_w, blk.last_b, stride=1, padding=1)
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

        src = torch.empty((2, 4, h, w), device=img0.device,
                          dtype=torch.float32)
        src[:1, :3].copy_(img0)
        src[1:, :3].copy_(img1)
        src[:, 3].fill_(1.0)
        imgs = src[:, :3]
        feats = self._encode(src)
        grid = None
        gridv = None
        prev_mf = None

        for i in range(5):
            s = scales[i]
            ht, wt = h // s, w // s
            w0 = self._w0_for(i, timestep)
            blk_in = w0.shape[1]
            inp = torch.empty((n, blk_in, ht, wt),
                              device=img0.device, dtype=torch.float32)
            grid_cat = None
            if i == 0:
                _resize_into(imgs, inp[:, 0:6].view(2, 3, ht, wt))
                _resize_into(feats, inp[:, 6:14].view(2, 4, ht, wt))
            else:
                if s == 8 or s == 4:
                    lo, hi = s // 2 - 1, s // 2
                    grid_cat = _grid_chunks(grid, s, lo, hi, ht, wt)
                    _warp_chunks_into(imgs, grid_cat, ht, wt,
                                      inp[:, 0:6].view(2, 3, ht, wt))
                    _warp_chunks_into(feats, grid_cat, ht, wt,
                                      inp[:, 6:14].view(2, 4, ht, wt))
                elif s == 1:
                    _warp_into(imgs, gridv,
                               inp[:, 0:6].view(2, 3, ht, wt))
                    _warp_into(feats, gridv,
                               inp[:, 6:14].view(2, 4, ht, wt))
                else:
                    warped_im = _warp(imgs, gridv)
                    warped_ft = _warp(feats, gridv)
                    _resize_into(warped_im,
                                 inp[:, 0:6].view(2, 3, ht, wt))
                    _resize_into(warped_ft,
                                 inp[:, 6:14].view(2, 4, ht, wt))
                _resize_into(prev_mf, inp[:, 14:23])
                if s == 1:
                    _flow_from_grid_full(grid, inp[:, 23:27])
                elif grid_cat is not None:
                    _flow_from_grid_chunks(grid_cat, s, h, w, ht, wt,
                                           inp[:, 23:27])
                else:
                    _flow_from_grid_down(grid, s, inp[:, 23:27])
                if i == 4:
                    feats = None
                prev_mf = None
            inp[:, blk_in - 1].fill_(1.0)
            ps = self._run_block(i, inp, w0)
            del inp, grid_cat

            flow_low = ps[:, :4]
            upd = _resize(flow_low, h, w)
            groups = upd.reshape(2, 2, h, w)
            if i == 0:
                base, scale = _get_grid(img0.device, h, w)
                grid = torch.addcmul(base, groups, scale)
            else:
                grid.addcmul_(groups, scale)
            gridv = grid.permute(0, 2, 3, 1)
            if i < 4:
                prev_mf = ps[:, 4:13]
            else:
                mask_low = ps[:, 4:5]
                mask = mask_low if s == 1 else _resize(mask_low, h, w)
                warped = _warp(imgs, gridv)
                w0, w1 = warped[:1], warped[1:]
                torch.sigmoid_(mask)
                maskf = mask
                w1.lerp_(w0, maskf)
                result = w1

        if out is not None:
            out[:, :, :h, :w].copy_(result)
            return out
        return result
