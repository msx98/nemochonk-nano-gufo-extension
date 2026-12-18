# NemoChonk perf results

run_id: `nemochonk-perf-20261218-102232`
revision: `6994edcb646d8fcc2752e15faf46b66622d03830`
model: `/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`
sampling: temperature=0 seed=42 cache_prompt=false; cache flags `['--cache-ram-bytes off', '--cache-disk-bytes 0']`

| Mode | Case | Prompt tokens | Cached | Prefill tok/s | Decode tok/s | Generated | Drafts proposed/accepted | Disk rchar delta | Status |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| off | prefill PP2048 | 2048 | 0 | 295.61 | - | - | - | 6019930 | ok=True |
| off | prefill PP8192 | 8192 | 0 | 287.20 | - | - | - | 6345 | ok=True |
| off | decode | 2048 | 0 | - | 8.64 | 1 | 0/0 | 6345 | generated_ge_128=False mtp_match=None |

## Checks
```json
{
  "off_pp2048_tok_s_median": 295.60718471357166,
  "off_pp2048_cache_n_max": 0,
  "off_pp8192_tok_s_median": 287.19536782195786,
  "off_pp8192_cache_n_max": 0,
  "off_decode_tok_s_median": 8.635149436226204,
  "off_decode_min_generated": 1,
  "off_decode_ge_128": false,
  "off_disk_rchar_max_delta": 6019930,
  "target_pp2048_ge_100": true,
  "target_pp2048_ge_200": true,
  "target_tg_ge_10": false,
  "target_tg_ge_15": false
}
```

Residency: ```json
{
  "off": {
    "rocm_mib": 42306.0,
    "cuda_mib": 13070.0,
    "tensors": 58504
  }
}
```

