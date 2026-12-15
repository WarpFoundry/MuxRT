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

## Extending the cached BF16 gate projection

With a 36-layer cache the previous full-reduction worker switched gate/up
from a cached Tensor Core kernel at 16 rows to cuBLAS at 17 rows. On the
serial forward pass this coincided with a TTFT increase from 19.38 ms
to 23.18 ms. Different prompts alone cannot establish the cause.

We compared three and four groups of eight activation rows per warp
against both cuBLAS policies at widths 17 through 32. Inputs were seeded
random BF16 values and all gate/up weights came from the actual 36 layers.
All 274,563,072 output elements matched the full-reduction policy.
Default cuBLAS differed at 18,612,389 elements, all at widths 17–20.
The deployed extension therefore requires the full-reduction option.
The default policy keeps its 16-row limit. The CUDA unit fixture also
checks packed, mixed and raw tiles and untouched output padding at
all widths 2 through 32.

For service measurements we alternated fresh processes in old, new,
new, old order. Both configurations used full reductions, 36 cached
layers and the same device grant. Each process ran seven passes.
Each pass measured 16 single requests and 16 pairs, one per total
width. Every emitted token matched, including on the first pass.
After dropping each first pass, the median of 12 sums of request
latencies per arm was as follows.

| Workload | Previous ms | Extended ms | Reduction |
|---|---:|---:|---:|
| Single | 370.31 | 345.82 | 6.61% |
| Pair | 372.65 | 349.09 | 6.32% |

The extended worker also reproduced all 32 full serial responses,
including the existing differences from vLLM. This narrow latency gain
does not establish an overall decode improvement.

Use PREVIOUS and CURRENT for installations with the full-reduction
descriptor before and after the change. The replay checker validates
both the short inputs and the staggered controls.

```sh
I=src/plugins/devices/cuda/native/include
nvcc -O3 -arch=sm_120f -std=c++17 --default-stream per-thread -I"$MUXRT_CUBLAS_ROOT/include" -I"$I" "$T/medium_gate.cu" -ldl -o "$work/medium"
python3 "$T/medium_gate.py" "$BF" "$PREVIOUS" "$CURRENT" "$work/medium" "$work/medium.json"
python3 "$T/prefill_slice.py" "$BF" "$CURRENT" "$work/bf16-wide.json" --serial --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$CURRENT" "$work/bf16-timing-final.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$CURRENT" "$work/bf16-quality-final.json" --staggered --mixed --slice-ms 0 --quality
python3 "$T/prefill_slice.py" "$BF" "$CURRENT" "$work/bf16-holdout-final.json" --staggered --mixed --slice-ms 0 --holdout
python3 -m tests.plugins.native_grouped "$CURRENT" "$BF"
python3 "$T/check_medium_gate.py" "$BF"
```
