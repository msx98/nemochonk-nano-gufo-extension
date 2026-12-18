# NemoChonk Nano Gufo extension

Gufo source extension for the original Mistral NemoChonk Nano-95B-A7B.
Works on my weird setup and custom Gufo build, but could serve as a good starting point for normal Strix Halos.

Built for Strix Halo 385 64GB + NVIDIA 4070 Ti Super 16 GB in layer parallelism mode, yielding ~400 pp and ~18 tg with MTP (I don't remember base decode but it was slower). Vision, tool calls, chat template all supposedly work. Fully resident, tested with 131k ctx in fp16.

In order to adapt this to a normal Gufo, you will probably need to remove stuff related to NVIDIA placement, and maybe tune kernels because mine has 32 CUs and the Halo 385 has 40. Kernels on my setup probably aren't tuned either, and I aim to spank my agent repeatedly until it reaches about 1200 pp and 50-60 tg or until I give up. I have spent $10 of tokens on this piece of crap.

# AI slop below

The reference implementation is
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
  in ROCm UMA or CUDA VRAM when selected, and rejects insufficient budgets.
  No expert streaming, host disk reads, or page-backed weights during inference.
  The checkpoint object may be destroyed immediately after successful upload.
- HIP device allocation or explicit pinned mapped UMA for an integrated
  GPU; CUDA primary-context device allocation using the driver library.
  Device allocations are RAII, and the GPU target requires HIP.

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

The native runner is registered in the main Gufo release build and the
`nemochonk-nano` preset is in `/app/gufo/models.ini`. It supports Tekken
tokenization, text generation, lazy vision encoding, RAM/disk prefix cache,
and optional depth-3 MTP. See HANDOVER2.md and HANDOVER3.md for the actual
launch paths and benchmark archive.

## Performance work and qualification

The candidate integrates BF16 BLAS prefill with resident MXFP8-rounded
weights, grouped MXFP4 experts, chunkwise GDP and batched sparse MQA,
cache-only MTP prompt prefill and transactional target verification.
GPU kernels and isolated MTP continuation have been tested on real devices;
full-model numerical/throughput qualification is separate. See
PERF_PROGRESS.md for measured results and pending acceptance checks. Do not
interpret an optimized kernel test as evidence of end-to-end speedup.
