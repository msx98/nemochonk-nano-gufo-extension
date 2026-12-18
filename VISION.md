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
  reads all 3.11 GiB of vision tensors into one BF16 device allocation, and loads
  `libnemochonk_vision_{hip,cuda}.so`. `Unload()` or destruction releases weights,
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

All activations/accumulation are FP32 with BF16 weights (no intermediate BF16
truncation); this is close to the BF16 reference but not bit-identical to a
BF16-activation vLLM run.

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
  Reserve ~3.12 GiB device memory for the lazy allocation (ROCm UMA default,
  or pass `VisionOptions{device=kCuda, ordinal=cuda_device}`); workspace at
  max 1540x1540 is ~1.22 GiB and is released by `Unload()`.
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
