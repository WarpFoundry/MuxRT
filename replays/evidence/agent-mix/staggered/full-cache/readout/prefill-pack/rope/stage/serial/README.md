# Single outstanding request on RTX 5060 Ti

The [workspace worker](../README.md) and vLLM 0.35.0 each ran the same
16 distinct token sequences from the length fixture in forward then
reverse order after one warm request. Each pass contains 6,582 prompt
tokens. Every request emits 64 greedy tokens, ignoring EOS. The two
engines run separately with two available sessions, only one active,
1,024 positions, 288 MiB BF16 KV, 16-token pages, no prefix reuse,
no pruning and no speculative decoding. BF16 uses full matmul reductions
on both sides. NVFP4 uses the same public quantized checkpoint and
standard reduction settings. This panel stresses lengths and contains
repeated input fragments. It has no task labels.

## Rates

Prompt throughput divides all input tokens by total time to first token.
Decode divides 2,016 tokens by the sum of first-to-last token intervals.
Client throughput divides 2,048 output tokens by the sum of wall times.
MuxRT phase timestamps measure admission through worker step completion.
vLLM timestamps measure asynchronous API invocation and packet receipt.
The phase boundaries include different host costs. Both wall clocks
cover submission through retrieval of the entire answer, including the
MuxRT CLI pipe and JSON parsing. All rates are tokens per second.

| Precision | Engine | Prompt | Decode | Client | Equal output sequences |
|---|---|---:|---:|---:|---:|
| BF16 | MuxRT | 5620.28 | 53.73 | 51.30 | 24/32 |
| BF16 | vLLM | 5127.85 | 48.34 | 46.26 | 24/32 |
| NVFP4 | MuxRT | 20707.49 | 125.46 | 122.42 | 32/32 |
| NVFP4 | vLLM | 15671.50 | 113.92 | 110.46 | 32/32 |

BF16 timing is diagnostic. Four prompts differ on both passes. At
lengths 8, 15, 17 and 32, divergence starts at zero-based output
positions 6, 2, 37 and 20 respectively. Both engines reproduced their
own answers across orders. No differing sequence is excluded.

NVFP4 matched all 2,048 output tokens on this panel. Paired resampling
of the 16 prompts, keeping both passes together, gives 95% percentile
intervals of 26.28–42.12% for prompt rate, 9.76–10.52% for decode and
10.45–11.22% for client throughput. These describe variation across
the sampled prompts within this run. They exclude process-to-process
uncertainty. The separate six NVFP4 item misses remain open.

## Replay

Use the previous worker with the full BF16 and default NVFP4 plugin
directories from the parent setup. Run GPU processes separately and
use a dedicated vLLM compilation cache for full reductions.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
python3 "$T/prefill_slice.py" "$BF" "$full" "$work/bf16-native.json" --serial --slice-ms 0
VLLM_CACHE_ROOT="$work/cache" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$work/bf16-vllm.json" --serial --full-reduction
python3 "$T/prefill_slice.py" "$FP" "$base" "$work/nvfp4-native.json" --serial --slice-ms 0
"$VLLM_PY" "$T/staggered_vllm.py" "$FP" "$work/nvfp4-vllm.json" --serial
python3 "$T/test_serial.py"
python3 "$T/check_serial.py" bf16 "$BF"
python3 "$T/check_serial.py" nvfp4 "$FP"
```

The final commands audit committed receipts. BF16 returns nonzero
on the eight sequence differences. The checker keeps the timing
comparison separate from the labelled task accuracy gate.
