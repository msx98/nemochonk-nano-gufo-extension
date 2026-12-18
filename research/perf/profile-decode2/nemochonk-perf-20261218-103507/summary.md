# NemoChonk perf results

run_id: `nemochonk-perf-20261218-103507`
revision: `6994edcb646d8fcc2752e15faf46b66622d03830`
model: `/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`
sampling: temperature=0 seed=42 cache_prompt=false; cache flags `['--cache-ram-bytes off', '--cache-disk-bytes 0']`

| Mode | Case | Prompt tokens | Cached | Prefill tok/s | Decode tok/s | Generated | Drafts proposed/accepted | Disk rchar delta | Status |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| off | prefill PP64 | 64 | 0 | 92.41 | - | - | - | 6019930 | ok=True |
| off | decode | 64 | 0 | - | 17.83 | 64 | 0/0 | 6345 | generated_ge_128=False mtp_match=True |
| mtp | prefill PP64 | 64 | 0 | 99.84 | - | - | - | 6020108 | ok=True |
| mtp | decode | 64 | 0 | - | 12.36 | 64 | 53/46 | 6345 | generated_ge_128=False mtp_match=True |

## Checks
```json
{
  "mtp_output_match": true,
  "mtp_decode_speedup": 0.6936349993666813,
  "off_pp64_tok_s_median": 92.41434281343632,
  "off_pp64_cache_n_max": 0,
  "off_decode_tok_s_median": 17.8254980472355,
  "off_decode_min_generated": 64,
  "off_decode_ge_128": false,
  "off_disk_rchar_max_delta": 6019930,
  "mtp_pp64_tok_s_median": 99.84297726166987,
  "mtp_pp64_cache_n_max": 0,
  "mtp_decode_tok_s_median": 12.364389326704973,
  "mtp_decode_min_generated": 64,
  "mtp_decode_ge_128": false,
  "mtp_disk_rchar_max_delta": 6020108,
  "target_pp2048_ge_100": false,
  "target_pp2048_ge_200": false,
  "target_tg_ge_10": true,
  "target_tg_ge_15": true
}
```

Residency: ```json
{
  "off": {
    "rocm_mib": 42306.0,
    "cuda_mib": 13070.0,
    "tensors": 58504
  },
  "mtp": {
    "rocm_mib": 44097.0,
    "cuda_mib": 13070.0,
    "tensors": 60585
  }
}
```

