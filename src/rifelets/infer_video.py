#!/usr/bin/env python3
"""Fast video frame interpolation CLI using FFmpeg pipes + rifelets.

Decodes with FFmpeg (bounded prefetch queue), runs the optimized RIFE engine,
encodes with FFmpeg (bounded writer queue) and muxes the original audio.
"""
from __future__ import annotations
import argparse
import json
import os
import queue
import shlex
import shutil
import subprocess
import sys
import threading

if sys.platform.startswith("linux"):
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
elif sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
from tqdm import tqdm


def _select_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _create_model(device, scale):
    from .model import RIFENet
    return RIFENet(device=device, scale=scale)


def _check_ffmpeg():
    missing = [b for b in ("ffmpeg", "ffprobe") if shutil.which(b) is None]
    if missing:
        sys.exit("rifelets: required FFmpeg tools not found on PATH: "
                 + ", ".join(missing)
                 + "\nInstall FFmpeg (with ffprobe) and ensure it is on PATH.")


def _probe(path: str):
    cmd = ["ffprobe", "-v", "error",
           "-show_entries",
           "stream=codec_type,width,height,avg_frame_rate,r_frame_rate,nb_frames"
           ":format=duration",
           "-of", "json", path]
    j = json.loads(subprocess.check_output(cmd, text=True))
    streams = j.get("streams", [])
    st = next(s for s in streams if s.get("codec_type") == "video")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)
    def frac(s):
        if "/" in s:
            a, b = s.split("/")
            return float(a) / float(b) if float(b) else 0.0
        return float(s)
    fps = frac(st.get("r_frame_rate", "0/1")) or frac(st.get("avg_frame_rate", "0/1")) or 30.0
    try:
        total_frames = int(st.get("nb_frames") or 0)
    except (TypeError, ValueError):
        total_frames = 0
    if total_frames <= 0:
        try:
            duration = float(j.get("format", {}).get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        if duration > 0:
            total_frames = max(1, int(round(duration * fps)))
    return int(st["width"]), int(st["height"]), fps, has_audio, total_frames


def _nvenc_available() -> bool:
    try:
        r = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.04",
             "-frames:v", "1", "-c:v", "h264_nvenc", "-f", "null", "-"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            timeout=10)
        return r.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _decode_thread(path, h, w, q, free_q, stop_evt, err):
    frame_bytes = h * w * 3
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path,
           "-fps_mode", "passthrough",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while not stop_evt.is_set():
            buf = free_q.get()
            if buf is None:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                free_q.put(buf)
                break
            arr = buf.numpy()
            arr[:] = np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)
            q.put(buf)
    except Exception as e:  # pragma: no cover
        err.append(str(e))
    finally:
        proc.stdout.close()
        serr = proc.stderr.read().decode(errors="ignore")
        rc = proc.wait()
        if rc != 0 and rc != -9 and serr:
            err.append(serr)
        q.put(None)


def _encode_thread(enc_cmd, q, free_q, stop_evt, err):
    proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        while not stop_evt.is_set():
            buf = q.get()
            if buf is None:
                break
            proc.stdin.write(buf.numpy())
            free_q.put(buf)
    except Exception as e:  # pragma: no cover
        err.append(str(e))
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        serr = proc.stderr.read().decode(errors="ignore")
        rc = proc.wait()
        if rc != 0:
            err.append(serr or f"ffmpeg encode failed ({rc})")


def main(argv=None):
    p = argparse.ArgumentParser(description="Fast RIFE video interpolation (FFmpeg pipes)")
    p.add_argument("input", help="input video")
    p.add_argument("--scale", type=float, default=1.0,
                   help="internal pyramid scale: 1.0 = best quality, "
                        "0.5 = faster 4K at slightly lower quality")
    p.add_argument("--multi", type=int, default=2,
                   help="output frame-rate multiplier (default 2)")
    p.add_argument("--encoding-options", metavar="FFMPEG_FLAGS", default=None,
                   help="override FFmpeg encoder flags, shell-style quoted "
                        "(e.g. '-c:v libx264 -crf 20 -preset fast')")
    args = p.parse_args(argv)
    _check_ffmpeg()

    if args.multi < 2:
        p.error("--multi must be >= 2")
    assert args.scale <= 1.0, "scale > 1 not supported"

    nvenc_flags = ["-c:v", "h264_nvenc", "-preset", "fast",
                   "-rc", "vbr", "-cq", "21", "-b:v", "0",
                   "-pix_fmt", "yuv420p"]
    x264_flags = ["-c:v", "libx264", "-preset", "fast",
                  "-crf", "21", "-pix_fmt", "yuv420p"]
    if args.encoding_options is not None:
        enc_flags = shlex.split(args.encoding_options)
        if not enc_flags:
            p.error("--encoding-options requires non-empty FFmpeg flags")
    elif _nvenc_available():
        enc_flags = nvenc_flags
    else:
        enc_flags = x264_flags

    torch.set_grad_enabled(False)
    dev = _select_device()

    w, h, in_fps, has_audio, total_in = _probe(args.input)
    out_fps = in_fps * args.multi
    tmp = max(1, int(round(64 / args.scale)))
    ph = ((h - 1) // tmp + 1) * tmp
    pw = ((w - 1) // tmp + 1) * tmp

    model = _create_model(dev, args.scale)
    out_buf = torch.empty((1, 3, ph, pw), device=dev,
                          memory_format=torch.contiguous_format)
    total_model_frames = ((total_in - 1) * (args.multi - 1)
                          if total_in > 1 else None)
    progress = tqdm(total=total_model_frames, desc="Interpolating",
                    unit="frame", dynamic_ncols=True, file=sys.stderr)

    stem, ext = os.path.splitext(args.input)
    out_path = f"{stem}-{args.multi}x{ext or '.mp4'}"
    tmp_out = out_path + ".tmp_noaudio.mp4"

    # Bounded queues: raw input frames, output frames (ring of 3)
    pinned = dev.type == "cuda"
    read_q: queue.Queue = queue.Queue(maxsize=4)
    write_q: queue.Queue = queue.Queue(maxsize=3)
    free_q: queue.Queue = queue.Queue()
    for _ in range(3):
        free_q.put(torch.empty((h, w, 3), dtype=torch.uint8,
                               pin_memory=pinned))
    stop_evt = threading.Event()
    dec_err, enc_err = [], []

    dec_free_q: queue.Queue = queue.Queue()
    for _ in range(4):
        dec_free_q.put(torch.empty((h, w, 3), dtype=torch.uint8,
                                   pin_memory=pinned))
    dec_t = threading.Thread(target=_decode_thread,
                             args=(args.input, h, w, read_q, dec_free_q, stop_evt, dec_err),
                             daemon=True)
    dec_t.start()

    enc_cmd = [
        "ffmpeg", "-y", "-v", "error", "-nostdin",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
        "-r", f"{out_fps:.6f}", "-i", "-",
        "-movflags", "+faststart",
        *enc_flags, tmp_out,
    ]
    enc_t = threading.Thread(target=_encode_thread,
                             args=(enc_cmd, write_q, free_q, stop_evt, enc_err),
                             daemon=True)
    enc_t.start()

    in_bufs = [
        torch.empty((1, 3, ph, pw), device=dev).zero_()
        for _ in range(2)
    ]

    def fill_input(buf, dst):
        x = buf.permute(2, 0, 1).to(torch.float32).mul_(1.0 / 255.0)
        dst[0, :, :h, :w].copy_(x)
        dec_free_q.put(buf)

    def emit(t):
        img = (t[0, :, :h, :w] * 255.0).clamp_(0.0, 255.0)
        host = free_q.get()
        host.copy_(img.to(torch.uint8).to("cpu").permute(1, 2, 0))
        write_q.put(host)

    first = read_q.get()
    if first is not None:
        cur = 0
        I0 = in_bufs[cur]
        fill_input(first, I0)
        while True:
            raw = read_q.get()
            if raw is None:
                break
            nxt = 1 - cur
            I1 = in_bufs[nxt]
            fill_input(raw, I1)
            emit(I0)
            for k in range(1, args.multi):
                with torch.inference_mode():
                    model.forward(I0, I1, k / args.multi, out=out_buf)
                progress.update()
                emit(out_buf)
            cur = nxt
            I0 = in_bufs[cur]
        emit(I0)

    write_q.put(None)
    enc_t.join()
    dec_t.join(timeout=5)
    progress.close()
    if dec_err:
        print("decode error:", "; ".join(dec_err), file=sys.stderr)
    if enc_err:
        print("encode error:", "; ".join(enc_err), file=sys.stderr)
        stop_evt.set()
        sys.exit(1)

    # mux audio from source if available
    if has_audio:
        mux_cmd = ["ffmpeg", "-y", "-v", "error", "-nostdin",
                   "-i", tmp_out, "-i", args.input,
                   "-map", "0:v:0", "-map", "1:a?", "-c", "copy", "-shortest",
                   "-movflags", "+faststart", out_path]
        rc = subprocess.call(mux_cmd)
        if rc == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            os.remove(tmp_out)
        else:
            os.replace(tmp_out, out_path)
    else:
        os.replace(tmp_out, out_path)


if __name__ == "__main__":
    main()
