# NemoChonk perf results

run_id: `nemochonk-perf-20261218-102802`
revision: `6994edcb646d8fcc2752e15faf46b66622d03830`
model: `/home/models/mistralai/NemoChonk-Nano-95B-A7B-Preview`
sampling: temperature=0 seed=42 cache_prompt=false; cache flags `['--cache-ram-bytes off', '--cache-disk-bytes 0']`

| Mode | Case | Prompt tokens | Cached | Prefill tok/s | Decode tok/s | Generated | Drafts proposed/accepted | Disk rchar delta | Status |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| off | prefill PP64 | 64 | 0 | 116.49 | - | - | - | 6020008 | ok=True |
| off | decode | 64 | 0 | - | 14.79 | 32 | 0/0 | 6345 | generated_ge_128=False mtp_match=True |
| mtp | prefill PP64 | 64 | 0 | 96.50 | - | - | - | 6019940 | ok=True |
| mtp | decode | 64 | 0 | - | 14.21 | 32 | 24/23 | 6345 | generated_ge_128=False mtp_match=True |

## Checks
```json
{
  "mtp_output_match": true,
  "mtp_decode_speedup": 0.9610371433120818,
  "off_pp64_tok_s_median": 116.49210300761787,
  "off_pp64_cache_n_max": 0,
  "off_decode_tok_s_median": 14.78620521908223,
  "off_decode_min_generated": 32,
  "off_decode_ge_128": false,
  "off_disk_rchar_max_delta": 6020008,
  "mtp_pp64_tok_s_median": 96.50100416683195,
  "mtp_pp64_cache_n_max": 0,
  "mtp_decode_tok_s_median": 14.21009242417298,
  "mtp_decode_min_generated": 32,
  "mtp_decode_ge_128": false,
  "mtp_disk_rchar_max_delta": 6019940,
  "target_pp2048_ge_100": false,
  "target_pp2048_ge_200": false,
  "target_tg_ge_10": true,
  "target_tg_ge_15": false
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

