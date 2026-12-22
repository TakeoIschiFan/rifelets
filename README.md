# rifelets

**rifelets** is an efficient re-implementation of [RIFE frame
interpolation](https://github.com/hzwer/ECCV2022-RIFE) for lower-end consumer GPUs (<= 8GB VRAM). RIFE for the VRAM-lets.



## Install

Install with `uv`

```bash
uv tool install git+https://github.com/takeoischifan/rifelets
```

### Requirements

- Linux, macOS (Apple Silicon) or Windows
- A recent-ish Python toolchain (tested on 3.12)
- `ffmpeg` and `ffprobe`


## Usage

```bash
# doubles framerate
rifelets input.mp4

# 4x frame rate
rifelets input.mp4 --multi 4

# sensible ffmpeg encoding settings are chosen by default, override them if you know what you are doing
rifelets input.mp4 --encoding-options "-c:v libx265 -crf 23 -preset fast"

# print all options
rifelets --help
```

## Benchmarks

Speeds on my RTX 2080 SUPER (8 GB)

| Input  | rifelets latency | Upstream latency | Speed vs upstream | rifelets peak alloc | Upstream peak alloc | Peak memory vs upstream |
|---|---:|---:|---:|---:|---:|---:|
| 720p  | **11.4 ms** | 22.7 ms | **2.0×** | 398.0 MB | 939.0 MB | **2.4× less** |
| 1080p | **25.5 ms** | 50.8 ms | **2.0×** | 860.2 MB | 2040.2 MB | **2.4× less** |
| 4K  | **93.1 ms** | OOM | — | 3168.1 MB | OOM | — |



## Other Stuff

Contributions via standard github PRs welcome. If they are of good quality I will take a look at them.

RIFE and the bundled RIFE 4.26 weights are from
[hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE) (MIT License).

`rifelets` is released under the MIT License; see [LICENSE](LICENSE).

