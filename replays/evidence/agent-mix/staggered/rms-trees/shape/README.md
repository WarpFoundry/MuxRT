# Prefill chunk boundaries on RTX 5060 Ti

We replayed the [NVFP4 RMSNorm experiments](../README.md) with a host
observer on vLLM 0.35.0. Each step records the scheduler's token counts.
The fresh 128 and 320 compiled artifacts matched the earlier SHA-256
fingerprints. All first tokens matched the corresponding archived runs.
The observer adds host work. These records are for numerical analysis only.

For each 796-token prompt, a 320-token budget assigned 319, 319 and 158
tokens while decoding another request. The isolated prompt received 320,
320 and 156. MuxRT ordinarily uses 266, 265 and 265. We built private
workers that fill the observed remaining budget on each mixed step.
They use the prior 16/8 multiply-add variant at 128 and 16/16 at 320.
The same checkpoint and greedy configuration apply throughout.

| Budget | Panel | vLLM solo vs mixed / 32 long | MuxRT balanced vs filled / 64 | Filled vs vLLM mixed / 64 |
|---|---|---:|---:|---:|
| 128 | Original | 0 | 0 | 0 |
| 128 | Independent | 0 | 0 | 0 |
| 320 | Original | 0 | 0 | 14 |
| 320 | Independent | 3 | 0 | 4 |

Counts measure first-token differences. The 128 balanced reference is
the earlier 16/8 run with MuxRT's default mixed cap of 320. The earlier
128 cap test separately checked the uncontracted kernels. The three
vLLM changes were zero-based rows 15, 27 and 31, all 895 tokens. Solo
and paired execution differ in batch composition as well as boundaries.

## Isolated attention

With seed 130 we reused identical BF16 queries and shuffled KV pages
across all schedules. We checked every output channel for prompt lengths
463, 607, 751, 796 and 895 at both budgets, in solo, paired filled and
paired balanced calls. The long request had 32 query heads, eight KV
heads and 128 channels per head. The second request advanced one token
on disjoint pages. All 86,310,912 long-row BF16 elements matched between
MuxRT span attention and vLLM FA2, and across schedules within each
implementation. This checks synthetic inputs. It does not establish
equality of the projections or live QKV values entering attention.

## Reproduction

Use the parent environment and the original fresh compilation cache.
Run one service at a time for each cap and task (quality or holdout).

```bash
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
"$VLLM_PY" "$T/staggered_vllm.py" "$FP" ref.json --cap "$CAP" "--$TASK" --dispatch >ref.log 2>&1
python3 "$T/nvfp4_profile.py" ref.log "$VLLM_CACHE_ROOT" ref.json >profile.json
python3 "$T/prefill_boundaries.py" "$BIN" "$TMP/$CAP" "$CAP"
python3 "$T/prefill_slice.py" "$FP" "$TMP/$CAP/bin/muxrt" native.json --staggered --mixed --slice-ms 0 --chunk "$CAP" "--$TASK"
nvcc -std=c++17 -O3 -arch=sm_120f -I"$I" --shared -Xcompiler -fPIC "$T/span_boundaries.cu" -o span.so
"$VLLM_PY" "$T/span_boundaries.py" span.so span.json
python3 "$T/check_prefill_boundaries.py" "$FP"
```

Build each private worker once. The checker reads archived receipts under
each budget and task. It verifies the frozen compilation profiles,
checkpoint, GPU, token counts, overlap, mixed dispatches and chunk sizes.
