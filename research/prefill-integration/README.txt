Full-model chunked prefill equivalence/speed check on rocbox

Command:
ssh rocbox 'cd /app/gufo/extensions/nemochonk && sh tools/prefill_forward_check.sh && timeout 1200 ./build/prefill-forward-check'

Output:
opened_ms=417563 blocks=40
token_path_ms=8731.2 tok_s=7.33004
chunk_path_ms=2977.44 tok_s=21.495 speedup=2.93245
token_vs_chunk: exact_equal=1 differing=0 max_abs_diff=0
argmax token=1042 chunk=1042
split_intermediate_logits=0 position=64
token_vs_split: exact_equal=1 differing=0 max_abs_diff=0
argmax split=1042
reset_positions=0,0,0
exact_equal=1 differing=0 max_abs_diff=0
exact_equal=1 differing=0 max_abs_diff=0
PREFILL FORWARD CHECK PASS

Result:
- PASS
- token_vs_chunk exact_equal=1 differing=0 max_abs_diff=0, argmax 1042/1042
- token_vs_split exact_equal=1 differing=0 max_abs_diff=0, argmax 1042
- token path: 8731.2 ms, 7.33004 tok/s
- chunk path: 2977.44 ms, 21.495 tok/s, speedup=2.93245
- intermediate 32-token chunk returned no logits (0) and advanced position to 64
- reset positions all 0
