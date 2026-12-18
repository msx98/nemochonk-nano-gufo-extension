# NemoChonk Nano Gufo extension (in development)

Gufo source extension for the original Mistral NemoChonk Nano-95B-A7B
preview checkpoint at `/home/slow/files/NemoChonk`. No GGUF conversion or
checkpoint modification. The reference implementation is
https://github.com/mistral/Mistral5-NemoChonk-Preview (see the
`vllm/models/mistral/mistral_large5/nvidia` sources and
`vllm/models/mistral/common/layer_pattern.py`). This extension is original
code using the Gufo public extension interfaces; it does not vendor vLLM.

## Implemented

- Four-shard strict safetensors header + index verification, source handles
  retained during loading, tensor extents and checkpoint-specific shape checks.
- 72 sublayer positions grouped into 40 execution blocks: 32 GDP, 8 sparse
  MQA, 28 latent MoE FFNs and 4 dense FFNs. MoE weights live under the preceding
  mixer index, unlike dense FFNs.
- Packed MXFP4 expert descriptors and row decoding. The actual checkpoint
  has BF16 trunk tensors plus 112 FP32 qscale tensors; optional row conversion
  to E4M3 + E8M0 is provided, rather than treating these BF16 bytes as FP8.
- CPU reference operators for wide residual read/write, biased normalized
  sigmoid router, per-head GDP recurrence, and MXFP8 conversion.
- Full-residency planning and transactional upload. It reserves weight-only
  budgets on both devices, groups adjacent decoder blocks with the full
  512 experts per MoE, keeps all tensors (including vision and MTP by default)
  in ROCm UMA or CUDA VRAM, and rejects insufficient budgets. No expert
  streaming, host disk reads, or page-backed weights during inference.
  The checkpoint object may be destroyed immediately after successful upload.
- HIP device allocation or explicit pinned mapped UMA for an integrated
  GPU; CUDA primary-context device allocation using the driver library.
  Device allocations are RAII, and the GPU target requires HIP. This code
  has been compiled but not used to allocate the full model in a live process.

## Inspect the real weights

```sh
cd /app/gufo/extensions/nemochonk
tools/build-inspect.sh
build/nemochonk-inspect /home/slow/files/NemoChonk 49152 14848
```

The optional budgets are ROCm and CUDA **weight MiB**, after reserving
context-dependent KV/recurrent state, scratch, driver and host headroom.
Example from the downloaded checkpoint (raw BF16 + MXFP4, 256-byte tensor
alignment, vision and MTP included):

| Component | GiB |
|---|---:|
| Routed text experts | 44.625 |
| Text trunk | 6.453 |
| Input/output | 3.000 |
| MTP | 1.749 |
| Vision | 3.110 |
| Total weights | 58.938 |

Plan with 49152 / 14848 MiB weight budgets:
47282.193 MiB ROCm, 13070.062 MiB CUDA, 10 contiguous CUDA suffix blocks.
Not a runtime memory benchmark. Physical UMA availability must be checked
at model admission; failure must not silently spill to disk.

```sh
tools/build-reference-test.sh
build/reference-test /home/slow/files/NemoChonk
```

## Build integration

Add this directory to Gufo's source extension selection:
`-DGUFO_EXTENSION_DIRS=/app/gufo/extensions/nemochonk`. For explicit
selection also append `nemochonk` to the existing `GUFO_EXTENSIONS` list;
do not replace the installed Qwen providers. Build with the existing Gufo
GPU toolchain. Targets: `gufo_nemochonk` and `gufo_nemochonk_gpu`.

The provider advertises **unavailable** until the forward runner exists.
Do not add a live router profile or swap the running Gufo binary yet.

## Remaining native inference work

1. Wire the resident device tensor views into actual ROCm and CUDA operators,
   including chunked/paged GDP state, causal convolution, sparse DSA indexer
   and sparse MQA, latent MoE/squared ReLU, and the three residual streams.
2. Add GPU-to-GPU activation transfer at the chosen boundary, real session state
   accounting and prefix/cancellation/rollback support. No disk expert reads.
3. Add Tekken v15 tokenizer, native chat framing and Gufo TextModelRunner.
4. Establish logits parity against Mistral reference, then enable text;
   implement MTP and vision before advertising their capabilities.

The current code is a checkpoint loader, placement/uploader, and reference
operator foundation, not a running inference engine. Gufo's active binary and
models.ini were not modified.
