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

## BF16 scores at the first split

Both instrumented runs reproduced every token of their respective
unmodified serial runs. Compare only predictions with identical inputs,
including the first different token. Forward and reverse runs gave the
same results. Steps below start at one. Each gap subtracts the score of
the vLLM winner from that of the MuxRT winner within the same engine.
Subtracting log probabilities cancels the common log normalizer.

| Prompt length | Step | MuxRT ID | vLLM ID | MuxRT gap | vLLM gap |
|---:|---:|---:|---:|---:|---:|
| 8 | 7 | 17 | 16 | 0.125 | 0 |
| 15 | 3 | 13 | 382 | 0 | -0.125 |
| 17 | 38 | 3407 | 1773 | 0.125 | 0 |
| 32 | 21 | 33 | 5066 | 0 | -0.250 |

Across 1,674 shared steps including both orders, MuxRT had 18 tied
maxima and vLLM had 14. Replaying the MuxRT normalized inputs with
PyTorch 2.14.0 single-vector BF16 linear and full reductions changed
37,614 individual logits across the vocabulary. All five candidates
reported by vLLM had identical scores between the two projections of
the native input at every shared step. No winner changed.

Recomputing final RMSNorm from the MuxRT residual in FP64, then casting
to BF16, changed 24 activation elements and no winners. At each split
the entire normalized vector was identical to the native vector.
These substitutions leave the mismatch open. They do not establish
that the two engines produced identical residuals. The next comparison
needs the hidden state before the final norm. The FP64 computation and
score collection are offline diagnostics and excluded from timings.

Use a fresh directory and the full-reduction worker from the gate replay.
The raw file includes one warm request and uses about 1.24 GiB.

```sh
d=$(mktemp -d)
python3 "$T/serial_scores.py" "$CURRENT" "$d/probe"
cp "$(dirname "$CURRENT")/../plugins/qk-norm/plugin.json" "$d/probe/plugins/qk-norm/"
MUXRT_SCORE_FILE="$d/raw" python3 "$T/prefill_slice.py" "$BF" "$d/probe/bin/muxrt" "$d/native.json" --serial --slice-ms 0
VLLM_CACHE_ROOT="$work/cache" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$d/stock.json" --serial --full-reduction --scores
"$VLLM_PY" "$T/check_serial_scores.py" --capture "$BF" "$d/native.json" "$d/stock.json" "$d/raw" --output "$d/summary.json"
python3 "$T/check_serial_scores.py"
python3 -m unittest test_serial test_serial_scores
```

## Shared-prefix BF16 cache and attention boundaries

The cache readers compare newly written rows by absolute sequence position,
independent of physical page IDs. Both probes reproduced the reference
streams in both orders. Stop after predicting the first different token.
The two orders had identical hidden-state and cache digests within each
engine. Layer numbers below start at one.

| First different K or V for this row | Prompt rows | Decode rows |
|---|---:|---:|
| Layer 1 | 0 | 0 |
| Layer 2 | 136 | 14 |
| Layer 3 | 12,966 | 1,506 |
| Later | 60 | 118 |
| All layers equal | 2 | 4 |

At the four splits, in order of increasing prompt length, the two final
normalized hidden vectors differed in 2,128, 2,174, 2,163 and 2,234 of
2,560 elements. This compares the inputs to the vocabulary projection.
It does not assume the last residual is the source of the difference.

For the 30 prefills longer than four tokens, capture the first three
FlashAttention 2 calls in vLLM 0.35.0 after engine warmup. The one-token
case uses graph replay and is excluded from this attention comparison.
Check each K and V against the separate cache capture. With vLLM Q/K/V
and contiguous logical pages, the native span kernel reproduced all
three layers of BF16 attention outputs bit for bit. On the same prompts,
post-rotary Q from native execution matched layer 1, then differed in
109,474 and 15,650,794 elements on layers 2 and 3. At prompt position
three in each split case the second layer differed in 824 Q elements,
173 K elements and 287 V elements. These are upstream differences that
a comparison of attention kernels in isolation would miss.

These probes are for serial BF16 Qwen3-4B on this particular backend.
They copy device data to disk and cannot measure throughput. Use a fresh
absolute directory with at least 6 GiB for raw arrays. Set INC to
src/plugins/devices/cuda/native/include.

```sh
d=$(mktemp -d)
python3 "$T/serial_cache.py" "$CURRENT" "$d/native"
python3 "$T/serial_queries.py" "$CURRENT" "$d/queries"
for probe in native queries; do
  cp "$(dirname "$CURRENT")/../plugins/qk-norm/plugin.json" "$d/$probe/plugins/qk-norm/"
done
MUXRT_CACHE_FILE="$d/native.bin" python3 "$T/prefill_slice.py" "$BF" "$d/native/bin/muxrt" "$d/native.json" --serial --slice-ms 0
MUXRT_QUERY_FILE="$d/q.bin" python3 "$T/prefill_slice.py" "$BF" "$d/queries/bin/muxrt" "$d/q.json" --serial --slice-ms 0
export VLLM_CACHE_ROOT="$work/cache"
MUXRT_CACHE_FILE="$d/stock.bin" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$d/stock.json" --serial --full-reduction --scores --cache-dump
MUXRT_CACHE_FILE="$d/attention.bin" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$d/attention.json" --serial --full-reduction --scores --attention-dump
nvcc -std=c++17 -O3 -arch=sm_120f -shared -Xcompiler -fPIC -I"$INC" "$T/serial_attention.cu" -o "$d/span.so"
python3 "$T/check_serial_cache.py" --capture "$d"
"$VLLM_PY" "$T/check_serial_attention.py" --capture "$d" "$d/span.so"
python3 -m unittest test_serial test_serial_scores test_serial_cache
```

## First projection mismatch in the previous full-reduction worker

The 8, 15, 16, 17 and 32 token prompts share a three-token prefix.
In both orders, the first QKV and attention output projections matched
at their inputs and outputs. The first gate input differed only at
zero-based row 2, channel 1908. The gate/up, activated intermediate,
down output, next normalized input and second QKV output differed in
931, 810, 401, 186 and 1,306 components respectively. The 16-token
case still emitted the same tokens.

Reconstructing the residual from the checkpoint embedding and measured
attention output projection, FP64 weighted RMSNorm gives approximately
-0.08276366746 at that coordinate. Its nearest BF16 value matches the
previous native output (bits 48553). The vLLM output (48554) is adjacent.
Matching a reduction order establishes reproducibility on this control.
It does not imply that vLLM is a higher-precision numerical oracle.

Use the pre-change sources at 21b30da3 for the worker, with these replay
scripts. The probe uses TorchDispatchMode on the installed vLLM worker
during short prefills only. Both probes must reproduce all serial tokens
before any intermediate results are accepted.

```sh
export MUXRT_PRODUCT_DIR=$(mktemp -d)
d="$MUXRT_PRODUCT_DIR"
python3 "$T/serial_products.py" "$CURRENT" "$d/probe"
cp "$(dirname "$CURRENT")/../plugins/qk-norm/plugin.json" "$d/probe/plugins/qk-norm/"
python3 "$T/prefill_slice.py" "$BF" "$d/probe/bin/muxrt" "$d/native.json" --serial --slice-ms 0
VLLM_CACHE_ROOT="$work/cache" "$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$d/stock.json" --serial --full-reduction --scores --products
"$VLLM_PY" "$T/check_serial_products.py" --capture "$d" "$BF"
python3 "$T/check_serial_products.py"
```
