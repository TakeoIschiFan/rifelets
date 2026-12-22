# Optimization notes

This file records the pure-PyTorch fp32 optimization work and the ideas that
were tested and rejected, so the same experiments do not need to be repeated.

## Scope and constraints

- Single pure-PyTorch float32 engine for CUDA, MPS and CPU; bundled
  `src/rifelets/weights/flownet.pkl` only.
- No fp16, Triton, Inductor/`torch.compile`, CUDA-only kernels or other
  non-cross-platform paths.
- Must preserve upstream RIFE 4.26 fp32 parity (smooth-test max absolute
  difference `<= 2e-4` at scale 1.0 and 0.5, timesteps 0.25/0.5/0.75).
- Keep CLI behaviour, audio muxing and tqdm progress output.

## Current results

Same-process CUDA benchmark, RTX 2080 SUPER, fp32, scale 1.0, padded to
multiples of 64 (`torch.backends.cudnn.benchmark = True` for both models):

| Input (padded) | rifelets | upstream 4.26 | speedup | rifelets peak alloc | upstream peak alloc |
|---|---:|---:|---:|---:|---:|
| 720p (768x1280) | 11.4 ms | 22.7 ms | 2.0x | 398.0 MB | 939.0 MB |
| 1080p (1152x1920) | 25.5 ms | 50.8 ms | 2.0x | 860.2 MB | 2040.2 MB |
| 4K (3840x2176) | 93.1 ms | OOM | — | 3168.1 MB | OOM |

Peak allocation reduction is ~2.4x at 720p/1080p. Random full-res parity
maxdiff is ~0.04-0.09 with mean ~2e-4 (the original baseline shows the same
range because repeated fp32 convs amplify rounding). Smooth parity tests pass
at ~5e-6 to 8e-6 maxdiff; large 1152x1920 smooth input maxdiff ~1e-4.

## Implemented optimizations

All of the current engine transformations are mathematically exact
equivalents of the upstream fp32 graph (up to normal floating-point rounding).

### Load-time weight folding (`src/rifelets/_weights.py`)

1. **Encoder bias folding / constant channel.** Original encoder convs use
   native conv biases and 16 channels. Instead, each encoder conv bias is
   folded into a constant-one input channel at the center tap, and an extra
   constant-one output channel is carried through the encoder. LeakyReLU is
   applied only to the 16 real channels so the constant channel stays exactly
   one. This replaces separate bias-add kernels; the 17-channel kernels were
   faster than 16-channel convs with native bias on cuDNN.
   - `e_w0` consumes `[img0 or img1 (3ch), constant 1 (1ch)]` and emits
     16 real + 1 constant channel.
   - `e_w1`, `e_w2` take/emit the same 16 real + constant layout.
   - `e_w3` consumes 17 channels and emits 16 channels (after deconv
     conversion), which PixelShuffle(2) turns into 4 feature channels.
2. **ResConv beta and residual folding.** `beta` is a per-output-channel scale.
   Multiply each residual conv weight and bias by `beta` at load time, then add
   the identity residual into the center tap of the 3x3 weight (`W[:, :, 1, 1]`
   diagonal += 1). This removes the runtime beta multiply and residual add
   completely. The residual LeakyReLU remains in-place.
3. **ConvTranspose2d + PixelShuffle -> 3x3 conv + PixelShuffle.**
   `_deconv_to_conv_ps` rewrites a 4x4 stride-2 pad-1 transposed conv into a
   3x3 stride-1 conv and a pixel shuffle:
   - Encoder `cnn3`: `ConvTranspose(16->4)` -> 3x3 conv producing 16 channels,
     then PixelShuffle(2) -> 4 channels.
   - IFBlock `lastconv`: `ConvTranspose(in->52)` -> 3x3 conv producing 208
     channels, then PixelShuffle(4) -> 13 channels.
   This avoids slow transposed-conv kernels and lets cuDNN use standard convs.
4. **Drop unused final-block outputs.** Block 4 only needs flow (4ch) and mask
   (1ch); the 8 feature channels are never consumed. Slice `lastconv` to the
   first 20 of its 52 original output channels before conversion, so the last
   conv has 5*16=80 output channels instead of 13*16=208 and PixelShuffle(4)
   returns 5 channels instead of 13. This saves compute and final upsample
   work.
5. **Fold block flow scaling into `lastconv`.** Upstream multiplies the
   4 flow channels of each block by the block spatial scale `scale_i`. At load
   time the first 16 of the 52 original `lastconv` output channels (the four
   post-PixelShuffle flow channels) and their biases are multiplied by
   `scale_i`. No runtime multiply is needed.
6. **Timestep + conv0 bias channel merge.** `conv0.0.0` originally takes a
   constant timestep channel and has a bias. Move the timestep channel to the
   end, fold the bias into a constant-one channel at the center tap, and at
   runtime combine both constant channels into one input channel:
   `w_combined = w_const + timestep * w_timestep`. Since both inputs are
   spatially constant, the conv is linear in them. The merged weight tensor is
   cached per timestep in `_w0_for` (up to 32 entries). This reduces conv0
   input channels to 15 for block 0 (was 16) and 28 for blocks 1-4 (was 29).

### Forward pass (`src/rifelets/model.py`)

1. **Single source buffer with constant plane.** Allocate `src` as
   `(2, 4, H, W)`, copy `img0`/`img1` into the first 3 channels of each batch,
   fill channel 3 with 1.0, and keep `imgs = src[:, :3]` as a view for warps.
   The encoder consumes `src` directly with no separate concat or constant
   fill allocation.
2. **Planar cached grid and flow-from-grid representation.** Cache the base
   sampling grid as `(1, 2, H, W)` with per-axis linspace. Maintain the
   cumulative flow as a `(2, 2, H, W)` grid (`grid = base + flow * scale`)
   instead of keeping a separate full-resolution flow tensor and rebuilding a
   grid from flow every block. After each block, update `grid` in-place with
   `grid.addcmul_(groups, scale)` (allocated once with `addcmul` for block 0).
   `grid.permute(0, 2, 3, 1)` is passed to `grid_sample`.
3. **Reconstruct reduced-resolution flow directly from the grid.**
   `_get_flow_aux` caches `inv = 1/scale`, `k = inv/s` and
   `neg_base_scaled = -base_avg*k` per `(device, H, W, s)`:
   - For even block scale `s`, bilinear downsampling with
     `align_corners=False` at the output centers uses equal 0.25 weights on the
     2x2 source pixels at offsets `s/2-1` and `s/2`. For `s=2` this is exactly
     `F.avg_pool2d(grid, 2, 2)`; for larger even `s` it slices those two
     indices per axis and averages them.
   - Flow is then computed with a single `torch.addcmul(..., out=...)` into the
     block input slice (including the upstream `1/s` scaling).
   - For `s=1`, `_flow_from_grid_full` does the same from the full grid with
     `k = inv`. This avoids divergence from the grid representation.
4. **Exact chunked warp+downsample for `s=8` and `s=4`.**
   `_grid_chunks` extracts the same 2x2 center taps from the grid used by
   bilinear downsampling, rearranges them into a single wider grid
   (`4*wt` columns), and runs one `F.grid_sample` per source group (images or
   features). `_warp_chunks_into` averages the 4 taps with `torch.mean(...,
   out=...)` directly into the block input slice. Averaging the 4 bilinear
   samples is exactly equal to warping at full resolution and then bilinearly
   downsampling for even `s`. This avoids materializing full-resolution
   warped 6ch image and 8ch feature buffers. `_flow_from_grid_chunks` reuses
   the same `grid_cat` to compute the averaged grid and flow.
5. **Write into preallocated buffers with `.out` ops.** Per-block `inp` is
   allocated once; resizes use `aten.upsample_bilinear2d.out` (or `copy_` if
   sizes already match), `s=1` warps use `aten.grid_sampler_2d.out` directly
   into slices of `inp`, and the final result can be written into a caller
   `out` buffer. This avoids temporary output allocations and copies. Note:
   isolated `.out` kernels can benchmark slower than allocating versions, but
   the alternative (`grid_sample` + copy into `inp`) is slower overall for
   these slices. Avoid `convolution.out`.
6. **Avoid no-op resizes and history retention.** `_resize`/`_resize_into`
   return/copy directly when shape already matches (upstream does full
   interpolate even for scale factor 1). Only current `prev_mf` and current
   flow/grid are kept; `feats` and `prev_mf` are dropped before block 4 and
   `inp`/`grid_cat` are deleted after each block to release temporaries early.
7. **In-place activations and blend.** LeakyReLU is in-place on real channels,
   final sigmoid uses `torch.sigmoid_`, and the last merge uses
   `w1.lerp_(w0, maskf)`, replacing separate subtract/addcmul ops and the
   sigmoid allocation.

## Rejected experiments / why not to retry

- **v15/v16 direct warp at averaged grid coordinates** (faster ~0.9 ms):
  failed parity badly (~0.07 maxdiff on smooth 128 test after propagation).
  The average of 4 bilinear `grid_sample` results at neighboring coordinates
  is not equal to a single sample at the averaged coordinate when interpolation
  weights or border handling vary. Exact chunked warp must be kept.
- **v13 fusing block4 `prev_mf` upsample+conv**: 0.11 ms slower, more complex.
- **Encoder 16 channels with native conv bias**: 6.45 ms vs 5.44 ms isolated
  for the 17-channel bias-folded encoder; native bias adds ~0.25-0.36 ms per
  conv.
- **Encoder channels-last**: 8.45 ms vs 5.62 ms; much slower.
- **Combining 7 source channels into one wider `grid_sample`**: saves
  ~0.05 ms but costs ~0.26 ms to build the combined tensor.
- **Chunked warp for `s=2`**: slower than full-resolution warp + resize.
- **Folding all conv biases via an extra constant input or copy**: overall
  slower because extra channels/copies cost more than the bias-add kernels
  saved (odd channel counts hurt cuDNN). Only a tiny ~0.06 ms theoretical
  gain remained for bias-folding `lastconv` on blocks 3/4; not adopted.
- **Splitting block4 `conv0` input** (feats/imgs/both) to avoid `grid_sample`
  output copy: split_feats neutral (+0.01 ms), other splits slower.
- **Padding conv inputs** 28->29/32 channels, or trying encoder widths
  16/24/32: slower than 17-channel encoder.
- **Channels-last convs** overall: slower.
- **Interleaved chunk layout for mean**: slower than current layout.
- **Broadcast-expanded `addcmul` / `add` variants**: no gain over current
  ops; full-scale expansion slower.
- **`convolution.out`** and **`grid_sampler_2d.out` standalone**: slower than
  regular returns due wrapper/temp behavior; keep `.out` only where it writes
  directly into the needed input slice (and `upsample_bilinear2d.out`, which
  works on CPU and CUDA and was already present in the committed baseline).
- **`torch.backends.cudnn.benchmark_limit`** tweak: tiny conv gain but global
  side effect; not adopted. The model itself does not set global cuDNN flags.

## Profiling notes

Profiler breakdown of the current engine (CUDA events, 1152x1920 fp32,
~25.6 ms): convs ~11.2 ms (encoder ~5.3 ms including acts/shuffle), warps and
resizes ~4.4 ms, grid/flow ops ~2.3 ms, block activations ~1.6 ms, input prep
~0.3 ms. GPU kernels account for essentially all wall time (sum of kernels
~= wall), so further meaningful gains need fewer/larger GPU kernels or lower
traffic, not Python/CPU launch tweaks. Remaining bulk is convs, LeakyReLU,
bias-add kernels, and grid sampling.

Measurement caveats: CUDA clocks/allocator state cause a few percent
run-to-run variation; compare models in the same process with alternating
timing, and warm up both models. `torch.backends.cudnn.benchmark = True` is
set by the benchmark harness, not the model, because it causes a one-time
workspace spike (important on 8 GB cards). Use `torch.inference_mode()` and
`torch.set_grad_enabled(False)` when timing.

## Validation / reproduction

Parity and functional checks used during development:

- `scratch/tests/test_rifelets.py`: smooth 128x128 parity vs upstream 4.26 at
  scale 1.0 and 0.5, timesteps 0.25/0.5/0.75 (all maxdiff <= 8.3e-6), output
  buffer reuse, CPU vs CUDA (maxdiff ~8.4e-4).
- `.github/ci_smoke.py`: golden PSNR model smoke plus FFmpeg CLI/audio mux
  smoke; passes on CUDA and CPU (`CUDA_VISIBLE_DEVICES=""`).
- `scratch/tools/bench_rifelets.py`: same-process upstream vs rifelets
  timing, peak-alloc measurement and parity output.
  Example: `.venv/bin/python scratch/tools/bench_rifelets.py --h 1152 --w 1920
  --iters 30 --warmup 10`.
- `scratch/tools/ab_pair.py`: same-process alternating A/B timing between two
  prototype packages and parity against upstream.
- Larger 1152x1920 smooth input checked against upstream: maxdiff ~1e-4.
  Large random-noise inputs have maxdiff ~0.04-0.09 for both baseline and
  optimized engines due to chaotic amplification of fp32 rounding; compare
  against baseline behavior rather than expecting random-noise equality.

Hardware caveat: no GPU CI runners or MPS/Windows runtime verification were
available in the development environment; CPU and CUDA tested. CUDA/MPS/CPU
share the same PyTorch ops (including `.out` aten calls, which work on CPU).
