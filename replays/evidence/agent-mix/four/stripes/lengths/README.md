# Interleaved projection layouts at widths one and two

Compare the paired readout worker cc1dd425 and the interleaved worker
f59f349a on the same RTX 5060 Ti and Qwen3-4B-NVFP4 files. The CLI
executables and two-slot descriptors are identical. Both runs use greedy
generation, BF16 KV, 16-token pages and no pruning, prefix reuse or
speculative decoding. This extends the [four-way check](../README.md).

## Sustained decode

Keep both native services resident with 1024-token contexts. Warm each
width on each service before alternating their order over eight prompt
groups per width. Only one service generates at a time. Count 511 decode
intervals after the first token in each 512-token output. Rates pool
tokens and time. All 12288 output IDs matched.

| Width | Previous tok/s | Interleaved tok/s | Change | Faster groups |
| --- | ---: | ---: | ---: | ---: |
| 1 | 125.84 | 129.49 | +2.90% | 8/8 |
| 2 | 247.05 | 253.05 | +2.43% | 8/8 |

## Serial long contexts

Use two 4096-token slots per engine and the [eight lookup prompts](../../../extended/README.md).
Each process runs one warmup and then all prompts forward and backward,
generating 64 tokens per request. Each prompt counts once for correctness.
The final prompt uses 4032 input tokens. Compare the previous and current
workers with a private build that stores tokens of the same KV head
contiguously inside each page. Run previous, current, private, then
repeat in reverse order. The two-slot NVFP4 grant increases from
6454 MiB to 7137 MiB with the interleaved layout.

| Engine | Prefill tok/s | Decode tok/s | Client output tok/s | Correct /8 |
| --- | ---: | ---: | ---: | ---: |
| Previous A | 19417.71 | 115.11 | 94.44 | 5 |
| Interleaved A | 19443.57 | 117.86 | 96.24 | 5 |
| Private A | 19476.65 | 118.17 | 96.53 | 5 |
| Private B | 19463.54 | 117.43 | 96.03 | 5 |
| Interleaved B | 19420.78 | 117.81 | 96.25 | 5 |
| Previous B | 19350.20 | 114.77 | 94.12 | 5 |
| Fresh vLLM 0.35.0 | 17615.57 | 111.21 | 90.42 | 2 |

Both production runs led the fresh stock replay at all eight lengths
when combining forward and reverse orders. Pooled gains were 10.25–10.38%
for prefill and 5.94–5.98% for decode. The previous native worker used
the same prefill implementation. Decode improved 2.39% and 2.65% over
that worker. The private page order changed decode by +0.26% and −0.32%.
Keep the original page order.

All six native runs reproduced the historical native token streams.
The earlier vLLM capture scored 3/8 and the fresh one scored 2/8.
Both sets of correct answers were retained. This small lookup panel
includes only one question at each length. All engines missed the
three longest questions. It does not close the separate four-slot
asynchronous quality gate. Timings follow the original extended panel
with native dispatch completion versus vLLM host delivery.

## Replay

Use separate two-slot CLI trees with the previous and current worker.
For the long runs, use copies with the 4096-token descriptor change
described in the parent extended panel. Build the private worker before
applying that change. The vLLM command uses a private tuning cache
copied from the original four-way control. Use the vLLM environment
for that command. Gzip each output JSON beside this file in a scratch
checkout to audit fresh runs. The checker pins the recorded binaries.

```sh
T=replays/benchmarks/native_stock
python "$T/decode_turns.py" "$FP" "$OLD" "$NEW" "$OUT/turns.json"
python "$T/kv_page_order.py" "$NEW" "$OUT/private"
# After setting context_tokens to 4096 in the three long profiles
for run in old-a new-a head-a head-b new-b old-b; do
    case "$run" in old*) cli="$LONG_OLD" ;; new*) cli="$LONG_NEW" ;; head*) cli="$LONG_PRIVATE" ;; esac
    python "$T/prefill_slice.py" "$FP" "$cli" "$OUT/$run.json" --serial --extended --slice-ms 0
done
cp -r "$PREVIOUS_GROUPS_DIR/cache-control" "$OUT/cache"
FLASHINFER_AUTOTUNE_CACHE_DIR="$OUT/cache" python "$T/staggered_vllm.py" "$FP" "$OUT/stock.json" --serial --extended
python "$T/check_stripe_lengths.py" "$FP"
```
