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
    e_b0: torch.Tensor
    e_w1: torch.Tensor
    e_b1: torch.Tensor
    e_w2: torch.Tensor
    e_b2: torch.Tensor
    e_w3: torch.Tensor
    e_b3: torch.Tensor
    blocks: List[_BlockWeights]
    scales: List[int]


def _deconv_to_conv_ps(w: torch.Tensor, b: torch.Tensor,
                       ps_factor: int):
    """Convert ConvTranspose2d(4x4, stride 2, pad 1) into a 3x3 conv
    followed by PixelShuffle(2 * ps_factor).

    ``ps_factor`` is 1 when the original graph had no PixelShuffle after the
    transposed conv (encoding head), and 2 when the transposed conv output was
    followed by PixelShuffle(2) (IFBlock lastconv).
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


def load_weights(device, scale: float) -> _ModelWeights:
    dev = torch.device(device)
    sd = torch.load(DEFAULT_PKL, map_location="cpu", weights_only=True)
    sd = {k.replace("module.", ""): v for k, v in sd.items()
          if k.replace("module.", "").startswith(("encode.", "block"))}
    scales = [int(round(s / scale)) for s in BASE_SCALES]
    assert all(s >= 1 for s in scales), "scale > 1 not supported"

    def w(t: torch.Tensor) -> torch.Tensor:
        return t.to(device=dev, dtype=torch.float32).contiguous()

    blocks: List[_BlockWeights] = []
    for i in range(5):
        p = f"block{i}."
        w0_raw = sd[p + "conv0.0.0.weight"].float()  # [out,in,3,3]
        b0_raw = sd[p + "conv0.0.0.bias"].float()
        # The original timestep channel sits at index 14.  We drop it from
        # there and append it after the real input channels.  We pad the input
        # to a multiple of 8 so cuDNN takes its aligned fast path; at runtime
        # the appended channel is filled with the timestep value (and the
        # remaining padded weights are zero).
        ts_idx = 14
        keep = [c for c in range(w0_raw.shape[1]) if c != ts_idx]
        w0_keep = w0_raw[:, keep, :, :]
        w_ts = w0_raw[:, ts_idx, :, :]
        w0_keep = torch.cat([w0_keep, w_ts.unsqueeze(1)], dim=1)
        # Fold the conv0 bias into a constant-one input channel placed right
        # after the timestep channel (center tap only so edge pixels still get
        # the full bias under zero padding).
        w_bias = torch.zeros((w0_keep.shape[0], 1, 3, 3), dtype=torch.float32,
                             device=w0_keep.device)
        w_bias[:, 0, 1, 1] = b0_raw
        w0_keep = torch.cat([w0_keep, w_bias], dim=1)
        in_aligned = (w0_keep.shape[1] + 7) // 8 * 8
        if in_aligned != w0_keep.shape[1]:
            pad = torch.zeros((w0_keep.shape[0],
                               in_aligned - w0_keep.shape[1], 3, 3),
                              dtype=torch.float32, device=w0_keep.device)
            w0_keep = torch.cat([w0_keep, pad], dim=1)
        w1 = sd[p + "conv0.1.0.weight"]
        b1 = sd[p + "conv0.1.0.bias"]
        res_w, res_b = [], []
        for r in range(8):
            wr = sd[p + f"convblock.{r}.conv.weight"].float()
            br = sd[p + f"convblock.{r}.conv.bias"].float()
            beta = sd[p + f"convblock.{r}.beta"].float().view(-1)
            wr = wr * beta.view(-1, 1, 1, 1)
            br = br * beta
            res_w.append(w(wr))
            res_b.append(w(br))
        last_w = sd[p + "lastconv.0.weight"].float().clone()  # [in,52,4,4]
        last_b = sd[p + "lastconv.0.bias"].float().clone()
        if i == 4:
            last_w = last_w[:, :20, :, :]
            last_b = last_b[:20]
        si = scales[i]
        last_w[:, :16, :, :] *= si
        last_b[:16] *= si
        last_w, last_b = _deconv_to_conv_ps(last_w, last_b, 2)
        blocks.append(_BlockWeights(
            w0=w(w0_keep), w1=w(w1), b1=w(b1),
            res_w=res_w, res_b=res_b,
            last_w=w(last_w), last_b=w(last_b)))

    e_w3 = sd["encode.cnn3.weight"].float()
    e_b3 = sd["encode.cnn3.bias"].float()
    e_w3, e_b3 = _deconv_to_conv_ps(e_w3, e_b3, 1)
    return _ModelWeights(
        e_w0=w(sd["encode.cnn0.weight"]), e_b0=w(sd["encode.cnn0.bias"]),
        e_w1=w(sd["encode.cnn1.weight"]), e_b1=w(sd["encode.cnn1.bias"]),
        e_w2=w(sd["encode.cnn2.weight"]), e_b2=w(sd["encode.cnn2.bias"]),
        e_w3=w(e_w3), e_b3=w(e_b3),
        blocks=blocks, scales=scales)
