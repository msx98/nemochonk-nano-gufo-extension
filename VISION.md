# NemoChonk vision tower (lazy Pixtral / Mistral3)

Files: `src/vision.hpp`, `src/vision.cpp`, `src/vision_kernels.cu`,
`tools/vision_test.cpp`. No existing source, CMake, runner, or INI file was edited.

## Public API (`src/vision.hpp`)

- `PlanImage(width, height)` -> `ImageGrid` with resized, 28-aligned dimensions,
  patch grid (`14px` patches), and merged token grid.
- `PreprocessRgb8(rgb, width, height)` -> `PreparedImage` (CHW FP32 pixels).
- `PlaceholderTokens(grid)` -> token IDs for one image (`10` image token,
  `12` row break, final `13` image end).
- `VisionTower(VisionOptions)` -> lazy loader. Construction touches neither the
  checkpoint nor device memory. First `Encode`/`EncodeRgb8` opens the checkpoint,
  loads `libnemochonk_vision_{hip,cuda}.so`. In the serving lazy mode,
  it streams original BF16 weights through two alternating 104 MiB layer
  slots (patch and projector groups use the same arena). The next group is
  read/uploaded concurrently with the current group; a completed GPU boundary
  is required before that slot can be overwritten. The standalone resident
  mode remains available as a numerical control. `Unload()` or destruction releases weights,
  kernels, and workspace. `loaded()` and `loaded_bytes()` expose state.
- `EncodePrepared`/`EncodeRgb8` return `VisionResult { grid, embeddings }` where
  `embeddings` is `[token_rows * token_cols, 3072]` row-major FP32.

## Exact preprocessing contract

Verified against `reference/vllm/model_executor/models/pixtral.py` and its
`MistralCommonImageProcessor` / `MistralCommonPixtralProcessor` path (the
processor registered for `MistralLarge5ForConditionalGeneration`), plus the
`mistral_common` `ImageEncoder` source and `tekken.json` image config:

1. Caller supplies RGB8 (mistral_common composites RGBA over white before RGB).
2. Longest edge `1540`: if `ratio = max(w,h)/1540 > 1`, set
   `w = max(round(w/ratio),1)`, `h = max(round(h/ratio),1)` (banker's rounding
   in Python/C `nearbyint`).
3. Token grid: `width_tokens = (w-1)//28 + 1`, `height_tokens = (h-1)//28 + 1`;
   target pixel size `width_tokens*28 x height_tokens*28` (`28 = 14*2`).
4. Resize original image directly to target with OpenCV `INTER_AREA` semantics:
   exact box-area integration when downscaling both axes, bilinear when either
   axis is upscaled. No intermediate uint8 quantization; float32 normalize.
5. Normalize each RGB channel: `(pixel/255 - mean) / std` with
   `mean = [0.48145466, 0.4578275, 0.40821073]`,
   `std = [0.26862954, 0.26130258, 0.27577711]`.

Note: Mistral3's HF `PixtralImageProcessor` uses floor sizing + bicubic, while
NemoChonk's registered Pixtral processor uses mistral_common's round sizing +
`INTER_AREA`; this implementation follows the NemoChonk path.

## Model math implemented

Weights are read verbatim from the checkpoint as BF16 (shapes validated on load).

1. Patch embed: rows `r,c` of each `14x14` patch flattened `(C,ph,pw)` and
   multiplied by `vision_encoder.patch_conv.weight` reshaped `[2048,588]`;
   `ln_pre` RMSNorm eps `1e-5`.
2. 30 pre-LN transformer layers, full bidirectional attention within an image
   (scale `1/sqrt(128)`, 16 heads x 128): RMSNorm eps `1e-5`; `wq/wk/wv/wo`
   `[2048,2048]`; 2D RoPE theta `10000` with angles
   `row * freq[2j]` for pairs `0..31` and `col * freq[2j+1]` for pairs `32..63`
   where `freq[i] = theta^(-2i/128)`; gated SiLU MLP
   `w2(silu(w1 x) * (w3 x))` with `w1,w3 [6144,2048]`, `w2 [2048,6144]`.
3. `pre_mm_projector_norm` RMSNorm eps `1e-5` (`rms_norm_eps` in params).
4. 2x2 spatial patch merger: channel-major concatenation `[d*4 + dr*2 + dc]`
   over each `2x2` block, then `patch_merger.merging_layer [2048,8192]`.
5. `vision_language_adapter`: `w_in [3072,2048]` -> GELU tanh approximate
   (`0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3)))`) -> `w_out [3072,3072]`.
   No biases: params set `adapter_bias=false` and checkpoint has only `.weight`.

Vision state and accumulation are FP32 with BF16 weights. The optimized
kernels round matrix operands (and attention probabilities) to BF16 for
matrix-core multiplication; softmax max/sum and residual updates remain FP32.
The scalar FP32-activation kernels remain available with
`NEMOCHONK_VISION_REFERENCE=1` set before starting Gufo. The optimized path
uses 64x64 GEMM tiles and 32x64 (ROCm) / 16x64 (CUDA) noncausal attention
tiles, FP32 online softmax, and no N^2 attention matrix. It preserves the
1540px preprocessing limit.

Each vision layer converts its FP32 K and V tensors once to BF16 (zero-padded
to a multiple of 64 key rows) into a workspace region reused later by the MLP
gate buffer. The packed attention path loads K/V BF16 fragments directly from
global memory instead of converting and staging them into shared memory for
every query tile; the original FP32/reference paths remain unchanged.

Kernel correctness/performance can be compared using
`tools/vision_kernel_test.cpp` with an optimized library and a saved scalar
reference library (or a separate copy of the optimized library; the test
selects scalar reference mode on its first call). On gfx1151 with
production-style pinned UMA allocations, 12100-patch, 16-head attention
improved from 1655 ms to 286 ms including 3.3 ms of K/V conversion (5.78x),
relative RMSE 0.00232 against the scalar output; device-memory measurements
improved from 1374 to 252 ms (5.44x). 1024-patch attention was 44.3 to
2.0 ms under pinned UMA.
Full 1540x1540 tower encoding (30 layers, 12100 patch tokens) improved from
65.0 s to 23.5 s (2.77x) with identical embedding checksums to 3 decimals.
CUDA was also verified: 12100-patch attention improved from 259 to 71 ms
(3.65x), relative RMSE 0.00232 against the scalar output.

## Integration hooks (owner files not edited)

- `extension.cmake`: add `src/vision.cpp` to `SOURCES` of `gufo_nemochonk_gpu`
  (it links `gufo::platform`, `gpu_allocators`, checkpoint/cache). Add a build
  target for the two kernel libraries, matching `tools/build-gpu-kernels.sh`:
  - HIP: `hipcc -std=c++17 -O3 --offload-arch=gfx1151 -fPIC -shared -x hip
    src/vision_kernels.cu -o <kernel_dir>/libnemochonk_vision_hip.so`
  - CUDA: `nvcc -std=c++17 -O3 -arch=sm_89 -Xcompiler=-fPIC --shared
    src/vision_kernels.cu -o <kernel_dir>/libnemochonk_vision_cuda.so`
- `runner.cpp`: keep `ForwardOptions::weights.vision = false` while using
  `VisionTower`'s own lazy load, otherwise vision weights are allocated twice.
  Lazy serving reserves ~208 MiB for the two weight slots rather than 3.11 GiB
  for all vision weights. The implementation is backend-independent (ROCm UMA
  is the current serving default; CUDA can use the same arena). Workspace at
  max 1540x1540 is ~1.16 GiB. The runner retains the tower only while at least
  5 GiB of host memory is available following encode. Otherwise it calls
  `Unload()` after extracting embeddings, allowing the next request to pass
  host/cache admission; a later uncached image lazily reloads the tower.
- Chat/prompt processing: for each image call `PlanImage(orig_w, orig_h)` and
  insert `PlaceholderTokens(grid)` into the prompt at the image position. This
  matches `image_token_id=10`, `image_break_token_id=12`,
  `image_end_token_id=13` from `params.json`/`tekken.json`. Count of token `10`
  is `token_rows*token_cols`.
- Prefill embedding injection: compute normal token embeddings for the prompt,
  then scan the image span in order; for each token id `10` replace its embedding
  row with the next row of `VisionResult.embeddings` (row-major merged grid).
  Tokens `12` and `13` remain normal language-model token embeddings. Do this
  for each image in order before the first text transformer layer; positions and
  KV slots include break/end tokens unchanged.

## Test evidence

Built and ran on rocbox with both kernel backends compiled:

- CPU preprocessing/placeholder checks pass.
- ROCm full lazy test: `vision-test /home/slow/files/NemoChonk <out> ROCM`
  passed: lazy before encode (`loaded=false`), then `bytes=3339231232`,
  `embeddings=27648` (84x84 -> 3x3 merged tokens x 3072), finite, non-zero,
  exact deterministic repeat, `Unload()` releases.
- CUDA full lazy test passed on the same checkpoint with
  `libnemochonk_vision_cuda.so` (84x84, same `bytes=3339231232`,
  `embeddings=27648`, `max_delta=0`).

Limitations: rocbox's host Python lacks torch/transformers/Pillow/cv2, so
preprocessing was verified against the reference source algorithms (dimensions,
normalization, interpolation) rather than a numerical cv2/Pillow diff, and the
GPU kernel output was not compared with a full PyTorch vision forward.

## Serving progress and disk continuations

Streaming requests with `return_progress=true` publish named vision load
(bytes of the initial weight group in lazy serving), workspace (bytes), patch
embedding, encoder layers (including their streamed weight reads), projection
and conditional unload stages. The subsequent ordinary `prompt_progress` frames
resume at the current token frontier and advance after every completed
language-model prefill batch (including batches within an atomic image span).
The stage counters never count towards the prompt's token counters.

The continuation identity is SHA-256 over the ordered image positions, token
counts and decoded RGB pixel digests. It is cumulative at image boundaries;
token equality alone cannot identify two same-grid images. Retain the
checkpoint immediately after the last complete image independently of the
text following it. The Nano profile uses disk-only checkpoint backing:
private snapshots are about 811 MB and a 1 GiB RAM backing cannot hold both
the old and new snapshots. Inline disk capture reads bounded pieces directly
from the state buffers, without allocating a second full snapshot. An active
session still retains its live state.

To exercise the live multimodal path on a single-session disk-only server:

```sh
python3 tools/vision_cache_sse_test.py /path/to/large-square-image.webp --url http://127.0.0.1:8080/v1/chat/completions
```

The test displaces the live session, changes the text after the original image
and requires a disk hit without vision processing, then changes the pixels
without changing the image grid and requires invalidation.

## Two-slot lazy serving validation (2026-12-19)

With the live 131072-context, mixed CUDA/ROCm text model resident, the previous
first-layer gap of about 132 s was reproduced on the all-resident vision path.
The two-slot arena pins 218120192 bytes (208.02 MiB) instead of 3339231232
bytes, without changing any vision arithmetic or 1540px dimensions.

- A live OpenCode request encoded the 55x55 merged grid (3025 embeddings) in
  about 23 s including lazy load/unload; the subsequent 6785-token prefill and
  92-token response completed successfully.
- Full `angel2.WEBP` regression: patch/first-layer transition 2.31 s, all
  vision stages completed in 41.1 s (slower streamed reads on this request);
  prefill advanced 0/1024/2048/3072/3109/4133/5157/5314.
- After live displacement, the identical image with a different question
  restored 3109 prefix tokens from disk, prefilling only 7 new tokens, 1.85 s
  response time. Changed pixels of the same 55x55 grid missed the cache,
  encoded in about 23 s (first layer 1.01 s), and completed in 33.27 s.
- Stream-only fixture (84x84) passed on CUDA and ROCm, 218120192 arena bytes,
  matching previous resident checksums (1840.15 CUDA, 1839.97 ROCm),
  deterministic repeated and post-unload encodes. The direct simultaneous
  resident-versus-streamed vector parity mode is included for an unloaded
  test host.

The first-layer delay is thus eliminated in these live runs, consistent with
pinning pressure; the precise internal HIP runtime spin site was not traced
(ptrace denied). CUDA reads are prefetched by the same arena logic; the
existing CUDA allocator uploads synchronously, so independent DMA/compute
overlap is not claimed.
