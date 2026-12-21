"""Cross-platform CI smoke tests (PyTorch engine + FFmpeg CLI)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from rifelets import RIFENet

GOLDEN = Path(__file__).resolve().parent / "golden_128.npy"


def make_inputs():
    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x = xx / (w - 1)
    y = yy / (h - 1)
    a = np.stack([
        0.5 + 0.4 * np.sin(2 * np.pi * x),
        0.5 + 0.4 * np.sin(2 * np.pi * (y + 0.2)),
        0.5 + 0.4 * np.sin(2 * np.pi * (x + y)),
    ], axis=0)[None]
    b = np.stack([
        0.5 + 0.4 * np.sin(2 * np.pi * (x - 0.08)),
        0.5 + 0.4 * np.sin(2 * np.pi * (y - 0.05 + 0.2)),
        0.5 + 0.4 * np.sin(2 * np.pi * (x + y - 0.1)),
    ], axis=0)[None]
    return torch.from_numpy(a).float(), torch.from_numpy(b).float()


def test_model():
    model = RIFENet(device="cpu", scale=1.0)
    a, b = make_inputs()
    with torch.inference_mode():
        out = model.forward(a, b, 0.5)
        out2 = model.forward(a, b, 0.5)
    assert out.shape == a.shape and out.dtype == torch.float32
    assert torch.isfinite(out).all()
    assert torch.equal(out, out2)
    golden = np.load(GOLDEN)
    diff = out.numpy() - golden
    mse = float((diff * diff).mean())
    psnr = 10.0 * np.log10(1.0 / mse) if mse > 0 else 99.0
    print(f"torch model golden PSNR: {psnr:.2f} dB, "
          f"range [{out.min():.4f}, {out.max():.4f}]")
    assert psnr > 40.0, psnr


def test_cli():
    env = os.environ.copy()
    env["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        inp = td / "in.mp4"
        out = td / "in-2x.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=30",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100",
            "-t", "0.2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-shortest", str(inp),
        ], check=True)
        subprocess.run([
            sys.executable, "-m", "rifelets", str(inp),
            "--encoding-options",
            "-c:v libx264 -preset ultrafast -pix_fmt yuv420p",
        ], check=True, timeout=600, env=env)
        assert out.exists() and out.stat().st_size > 0
        probe = subprocess.check_output([
            "ffprobe", "-v", "error", "-show_entries",
            "stream=codec_type,codec_name", "-of", "csv=p=0", str(out),
        ], text=True)
        streams = probe.strip().replace("\n", " | ")
        print("cli streams:", streams)
        assert "h264" in probe and "aac" in probe


if __name__ == "__main__":
    if "--write-golden" in sys.argv:
        model = RIFENet(device="cpu", scale=1.0)
        a, b = make_inputs()
        with torch.inference_mode():
            out = model.forward(a, b, 0.5)
        np.save(GOLDEN, out.numpy())
        print("wrote", GOLDEN)
    test_model()
    test_cli()
    print("CI SMOKE PASSED")
