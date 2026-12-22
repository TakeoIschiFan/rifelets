"""Shared float32 weight loading and folding for the RIFE 4.26 engine."""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List

import torch

DEFAULT_PKL = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "weights", "flownet.pkl")
BASE_SCALES = (16, 8, 4, 2, 1)


@dataclass
class _BlockWeights:
    w0: torch.Tensor
    w1: torch.Tensor
    b1: torch.Tensor
    res_w: List[torch.Tensor]
    res_b: List[torch.Tensor]
    last_w: torch.Tensor
    last_b: torch.Tensor


@dataclass
class _ModelWeights:
    e_w0: torch.Tensor
    e_w1: torch.Tensor
    e_w2: torch.Tensor
    e_w3: torch.Tensor
    blocks: List[_BlockWeights]
    scales: List[int]


def _deconv_to_conv_ps(w: torch.Tensor, b: torch.Tensor,
                       ps_factor: int):
    """Convert ConvTranspose2d(4x4, stride 2, pad 1) into a 3x3 conv
    followed by PixelShuffle(2 * ps_factor).
    """
    cin, cout = w.shape[0], w.shape[1]
    ps2 = ps_factor * ps_factor
    chunks = cout // ps2
    R = 2 * ps_factor
    v = torch.zeros((chunks * R * R, cin, 3, 3), dtype=torch.float32,
                    device=w.device)
    vb = torch.zeros((chunks * R * R,), dtype=torch.float32, device=b.device)
    rows = {0: ((0, 3), (1, 1)), 1: ((1, 2), (2, 0))}
    cols = {0: ((0, 3), (1, 1)), 1: ((1, 2), (2, 0))}
    for co in range(chunks):
        for dy0 in (0, 1):
            for dx0 in (0, 1):
                for dy2 in range(ps_factor):
                    for dx2 in range(ps_factor):
                        co_t = co * ps2 + dy2 * ps_factor + dx2
                        py = ps_factor * dy0 + dy2
                        px = ps_factor * dx0 + dx2
                        cm = co * R * R + py * R + px
                        vb[cm] = b[co_t]
                        for a, kh in rows[dy0]:
                            for bcol, kw in cols[dx0]:
                                v[cm, :, a, bcol] = w[:, co_t, kh, kw]
    return v, vb


def _with_const_out(w: torch.Tensor, const_in: int) -> torch.Tensor:
    """Append an output channel that is the constant-one input channel."""
    cout = w.shape[0]
    out = torch.zeros((cout + 1, w.shape[1], 3, 3), dtype=torch.float32,
                      device=w.device)
    out[:cout].copy_(w)
    out[cout, const_in, 1, 1] = 1.0
    return out


def _fold_bias(w: torch.Tensor, b: torch.Tensor, const_in: int) -> torch.Tensor:
    """Append a constant-one input channel carrying the conv bias."""
    cout, cin = w.shape[0], w.shape[1]
    out = torch.zeros((cout, cin + 1, 3, 3), dtype=torch.float32,
                      device=w.device)
    out[:, :cin].copy_(w)
    out[:, cin, 1, 1] = b
    return out


def load_weights(device, scale: float) -> _ModelWeights:
    dev = torch.device(device)
    sd = torch.load(DEFAULT_PKL, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items()
          if k.replace("module.", "").startswith(("encode.", "block"))}
    scales = [int(round(s / scale)) for s in BASE_SCALES]
    assert all(s >= 1 for s in scales), "scale > 1 not supported"

    def w(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=dev, dtype=torch.float32).contiguous()

    # Encoder: channel layout is [real..., constant_one].
    e0_raw = sd["encode.cnn0.weight"].float()
    e0_b = sd["encode.cnn0.bias"].float()
    e_w0_raw = torch.zeros((e0_raw.shape[0], 4, 3, 3), dtype=torch.float32)
    e_w0_raw[:, :3].copy_(e0_raw)
    e_w0_raw[:, 3, 1, 1] = e0_b
    e_w0 = _with_const_out(e_w0_raw, 3)

    e_w1_raw = sd["encode.cnn1.weight"].float()
    e_w1_raw = _fold_bias(e_w1_raw, sd["encode.cnn1.bias"].float(), 16)
    e_w1 = _with_const_out(e_w1_raw, 16)

    e_w2_raw = sd["encode.cnn2.weight"].float()
    e_w2_raw = _fold_bias(e_w2_raw, sd["encode.cnn2.bias"].float(), 16)
    e_w2 = _with_const_out(e_w2_raw, 16)

    e_w3_raw, e_w3_b = _deconv_to_conv_ps(
        sd["encode.cnn3.weight"].float(),
        sd["encode.cnn3.bias"].float(), 1)
    e_w3 = _fold_bias(e_w3_raw, e_w3_b, 16)

    blocks: List[_BlockWeights] = []
    for i in range(5):
        p = f"block{i}."
        w0_raw = sd[p + "conv0.0.0.weight"].float()
        b0_raw = sd[p + "conv0.0.0.bias"].float()
        ts_idx = 14
        keep = [c for c in range(w0_raw.shape[1]) if c != ts_idx]
        w0_keep = w0_raw[:, keep, :, :]
        w_ts = w0_raw[:, ts_idx, :, :]
        w0_keep = torch.cat([w0_keep, w_ts.unsqueeze(1)], dim=1)
        w_bias = torch.zeros((w0_keep.shape[0], 1, 3, 3), dtype=torch.float32)
        w_bias[:, 0, 1, 1] = b0_raw
        w0_keep = torch.cat([w0_keep, w_bias], dim=1)
        w0 = w0_keep

        w1 = sd[p + "conv0.1.0.weight"].float()
        b1 = sd[p + "conv0.1.0.bias"].float()

        res_w, res_b = [], []
        for r in range(8):
            wr = sd[p + f"convblock.{r}.conv.weight"].float()
            br = sd[p + f"convblock.{r}.conv.bias"].float()
            beta = sd[p + f"convblock.{r}.beta"].float().view(-1)
            wr = wr * beta.view(-1, 1, 1, 1)
            br = br * beta
            c = wr.shape[0]
            idx = torch.arange(c)
            wr[idx, idx, 1, 1] += 1.0
            res_w.append(w(wr))
            res_b.append(w(br))

        last_w = sd[p + "lastconv.0.weight"].float().clone()
        last_b = sd[p + "lastconv.0.bias"].float().clone()
        if i == 4:
            last_w = last_w[:, :20, :, :]
            last_b = last_b[:20]
        si = scales[i]
        last_w[:, :16, :, :] *= si
        last_b[:16] *= si
        last_w, last_b = _deconv_to_conv_ps(last_w, last_b, 2)
        blocks.append(_BlockWeights(
            w0=w(w0), w1=w(w1), b1=w(b1), res_w=res_w, res_b=res_b,
            last_w=w(last_w), last_b=w(last_b)))

    return _ModelWeights(
        e_w0=w(e_w0), e_w1=w(e_w1), e_w2=w(e_w2), e_w3=w(e_w3),
        blocks=blocks, scales=scales)
