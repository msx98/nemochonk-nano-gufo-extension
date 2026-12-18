# Sparse MQA kernel optimization evidence

Branch `perf/ext-sparse` (base `44ceb45`). Isolated kernel microbenchmark with
production dims: `B=1024`, `topk=2048`, `score_stride=131072`, index heads=4
width=128 stride=132, attention heads=16 width=256 kv_stride=528. Timings are
milliseconds per single kernel call; GPU idle during final runs.

## Changes in `src/device_kernels.cu`

- Specialized `index_score128` / `index_score_batch128` for 4x128 index dims:
  16-lane row groups, two rows per warp, branchless E4M3 decode with `e4m3x2`.
- Specialized `attention_batch_mqa16` for 16x256 MQA: one block per batch row,
  shared K/V tile across all 16 heads, single-pass online softmax, paired E4M3
  loads, vectorized scale application. Old kernels remain fallbacks for other
  dims.
- Specialized `attention_score_mqa16` / `attention_value_mqa16` decode paths
  with paired E4M3 loads.
- `topk_batch`: 3-pass 11/11/10-bit radix histogram, parallel suffix scan,
  warp-ballot compaction, parallel threshold tie handling, then bitonic sort.
- `e4m3`: branchless scalar decode; `e4m3x2` uses CUDA FP8 conversion on sm_89.

## Final timings (baseline -> final, speedup)

HIP (gfx1151, 32 CU) and CUDA (RTX 4070 Ti SUPER, sm_89) logs:
`baseline-sparse-{hip,cuda}.log`, `final-sparse-{hip,cuda}.log`.

HIP:
| base | index_score_batch | topk_batch | attention_batch | decode score/value |
|---:|---|---|---|---|
| 0 | 1.0406 -> 0.4493 (2.32x) | skip | 22.3280 -> 4.4172 (5.05x) | 0.0040/0.0034 -> 0.0033/0.0031 |
| 1024 | 2.8705 -> 1.0061 (2.85x) | skip | 67.3246 -> 12.9736 (5.19x) | 0.0899/0.5166 -> 0.0116/0.0665 |
| 4096 | 7.4992 -> 3.1098 (2.41x) | 2.0066 -> 1.0505 (1.91x) | 95.7809 -> 19.4585 (4.92x) | 0.1627/1.0226 -> 0.0201/0.1132 |
| 8192 | 13.9728 -> 5.8320 (2.40x) | 3.2772 -> 1.6342 (2.01x) | 99.9377 -> 17.9379 (5.57x) | 0.1619/1.0300 -> 0.0189/0.1082 |

CUDA:
| base | index_score_batch | topk_batch | attention_batch | decode score/value |
|---:|---|---|---|---|
| 0 | 0.3445 -> 0.0786 (4.38x) | skip | 7.6974 -> 1.6359 (4.71x) | 0.0020/0.0020 -> 0.0027/0.0020 |
| 1024 | 0.8931 -> 0.2177 (4.10x) | skip | 22.9341 -> 4.7663 (4.81x) | 0.0282/0.5867 -> 0.0052/0.0308 |
| 4096 | 2.4676 -> 0.6339 (3.89x) | 0.8786 -> 0.9675 (0.91x) | 31.5013 -> 6.3087 (4.99x) | 0.0553/1.1710 -> 0.0080/0.0587 |
| 8192 | 4.9861 -> 1.3558 (3.68x) | 3.3062 -> 0.9196 (3.60x) | 36.8876 -> 6.9413 (5.31x) | 0.0549/1.1931 -> 0.0078/0.0590 |

`decode_index_score` and `decode_softmax` are unchanged/also improved; see logs.
Predicted sparse kernel reduction for 7 ROCm sparse layers: 163.6 -> 34.1 ms
(base 0), 736.99 -> 165.33 ms (base 4096), 820.31 -> 177.83 ms (base 8192).
For the 1 CUDA sparse layer: 8.04 -> 1.71 ms, 34.85 -> 7.91 ms, 45.18 -> 9.22 ms.

## Validation

- `build.sh` builds `sparse-bench-{hip,cuda}` and `sparse-verify-{hip,cuda}`.
- `t10_kernel_test.sh` and built tests pass both backends (`final-t10-*.log`).
- Independent CPU-reference `sparse_verify` passes both backends
  (`final-verify-*.log`): `index_score128` lengths 1/37/8200,
  `index_score_batch128` at bases 0/37/2049, topk exact-order tie/extreme cases
  (all equal, needed==1 tie, many threshold ties, negative and positive zeros),
  heads=16 attention batch identity/topk boundary cases, and decode heads=16
  score/value for selected=1/37/2048.
