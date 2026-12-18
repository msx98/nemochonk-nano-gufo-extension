# NemoChonk native Gufo extension — handover

Status: 2026-12-18. Resume this implementation; do not restart from scratch.

## Goal and constraints

Load Mistral NemoChonk Nano-95B-A7B directly from `/home/slow/files/NemoChonk` (original four-shard safetensors). Reference: https://github.com/mistral/Mistral5-NemoChonk-Preview. Keep all inference weights resident across AMD ROCm UMA and NVIDIA CUDA VRAM, including all routed experts; no disk streaming during inference. Preserve existing Gufo providers and live service until this provider is validated.

## Current implementation

- `checkpoint.*`: strict checkpoint/index/shape validation, packed MXFP4 descriptors. Trunk is BF16 with FP32 qscales; optional MXFP8 conversion, not reinterpretation.
- `reference.*`: CPU reference operators for router, residual streams, GDP recurrence and quantization.
- `residency.*`, `gpu_allocators.*`: transactional full-residency planning and upload, HIP/pinned UMA and CUDA allocation.
- `device_kernels.cu`, `device_kernels.hpp`, `forward.*`: initial native execution implementation exists. `ForwardModel::Open`, `NewSession`, `StateBytes`, and `ForwardSession::Advance`, `Prefill`, `Reset` are present. Inspect these before implementing additional operators. README predates some of this work; do not assume the forward runner is absent or complete.
- `registration.cpp`: provider deliberately unavailable, probe only; no runner registered. `extension.cmake` includes forward.cpp in GPU target. Kernel build helper is `tools/build-gpu-kernels.sh`.

## Residency baseline

Checkpoint weights: 58.938 GiB including vision and MTP. Previously inspected plan with ROCm/CUDA weight budgets 49152/14848 MiB: 47282.193 MiB ROCm and 13070.062 MiB CUDA, ten contiguous CUDA suffix blocks. These are weight-only figures, not runtime measurements. Reserve KV, recurrent state, scratch, driver and host headroom separately. Do not silently spill or omit tensors.

## Resume in this order

1. Inspect existing forward and kernel code against Mistral reference, especially GDP state/convolution, sparse DSA/MQA, latent MoE, residual streams, and device boundary transfers. Identify actual missing operations rather than duplicating existing code.
2. Finish build integration for both GPU backends. Previous session reported individual C++ compilation but full build was blocked by disk space; this has not been independently revalidated. Current /app free space is about 4.6 GiB. Avoid unnecessary duplicate build trees.
3. Validate allocation and actual native forward execution; compare logits against reference before enabling provider. Check state footprint and physical UMA admission. Ensure session reset, cancellation, prefix reuse and rollback are correct; improve token-by-token prefill if needed.
4. Integrate Tekken v15 tokenizer, native chat framing and Gufo TextModelRunner. Enable text only after correctness is established; MTP and vision must not be advertised before implemented and validated.
5. Only then add a router profile and deploy, preserving existing Gufo providers and configuration.

## Build references

See README.md for checkpoint inspection and reference-test commands. Source extension selection: `-DGUFO_EXTENSION_DIRS=/app/gufo/extensions/nemochonk`; append `nemochonk` to existing explicit GUFO_EXTENSIONS if needed. Targets: gufo_nemochonk and gufo_nemochonk_gpu.

No build, inference test, service restart, or configuration change was performed while writing this handover. Full runtime correctness remains unverified.
