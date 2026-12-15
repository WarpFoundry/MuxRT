# NVFP4 attention output packing on RTX 5060 Ti 16 GB

The CUDA decoder feeds merged attention results directly into packed
output projection storage. It preserves BF16 rounding, scale layout
and per-channel accumulation order. Each token step saves one packing
launch per layer, or 36 launches for Qwen3-4B. No additional weight
layout or GPU reservation is used. This change applies to decode only.

## CUDA checks

The native regression compares all E2M1 codes and E4M3 scale bytes,
including untouched padding, against separate merge and pack launches.
It spans both graph widths, nine context boundaries and four scales.
The graph benchmark alternates separate and fused operations, with ten
graph replays per sample and 100 operations per replay. Each case has
one warmup and eleven measured samples per arm. In the paired case the
second context has 1024 minus the first zero-based index tokens.
Repeated inputs fit in cache. These timings exclude projections.

| First context | Single separate µs | Single fused µs | Pair separate µs | Pair fused µs |
|---:|---:|---:|---:|---:|
| 32 | 1.966 | 1.353 | 1.781 | 1.107 |
| 256 | 1.966 | 1.354 | 1.783 | 1.128 |
| 512 | 2.179 | 1.476 | 1.802 | 1.147 |
| 1024 | 2.293 | 1.527 | 1.781 | 1.126 |

## Engine comparisons

The initial 64-token experiment ran four fresh services in old, prototype,
prototype, old order, three trials each. The prototype explicitly named
the scalar store on the BF16 path. The final worker uses the backend
default for that path. The two binaries have distinct hashes. Across
six trials per arm the NVFP4 median decode rates were 240.31 and 239.92
tokens/s, a 0.16% decline. All continuations matched. This comparison
does not establish a short-request throughput improvement.

The sustained test kept the previous worker from bc37e160 and the final
worker loaded in separate services. Each processed a warmup for each
width followed by alternating, non-overlapping requests. Both processed
the same prompt before advancing, with order reversed on every pair of
runs. Single requests use every other prompt of the chat panel. Pairs
use all 16 prompts. Rates divide total generated tokens after the first
by the summed host completion intervals, 511 steps per request.

| Width | Previous tokens/s | Final tokens/s | Change | Faster runs |
|---|---:|---:|---:|---:|
| Single | 119.92 | 120.40 | +0.40% | 7/8 |
| Pair | 235.17 | 235.46 | +0.13% | 5/8 |

All 12,288 tokens matched across builds. These small differences are
within the variation seen in shorter runs. The kernel reduction is
repeatable in isolation. A consistent end-to-end increase from this
change remains unproven.

The final worker from 034fe19d ran the 16 chat prompts three times
at width two with 64 forced output tokens. The pinned vLLM 0.35.0
[FlashInfer controls](../recipe-pairs/README.md) use the same NVFP4
files and GPU, BF16 KV pages of 16 tokens, 288 MiB KV, greedy decoding,
no prefix reuse, no pruning and no speculation. The native reservation
remained 4,462 MiB. The BF16 regression uses the [paired BF16
control](../bf16-pair-cache/README.md).

| Median tokens/s | Native | vLLM |
|---|---:|---:|
| NVFP4 prefill | 18963.27 | 15025.55 |
| NVFP4 decode | 239.66 | 229.38 |
| BF16 prefill | 5546.08 | 5435.62 |
| BF16 decode | 105.67 | 96.41 |

All measured chat outputs matched their respective controls. The NVFP4
choice and sequence panels matched every control response, with 132/384
and 24/32 correct. The engine comparison includes prior optimizations.
It does not isolate the effect of the merged kernel.

## Local package check

The rc39 Linux archive SHA-256 was
`2fff296e0ef78986daa56692aa216afb920b0934aca892f6004c4dfdd07264c4`.
The release smoke test passed. Its dense worker and the final benchmark
worker were identical after normalizing the CUDA compiler's temporary
file identifier in the symbol table. Both local checkpoint directories
returned 42 for a Chinese request to add 17 and 25 via native chat.

## Reproduction

Use the same host with the previous and candidate CUDA workers in
separate installation directories. The sustained test needs capacity
for two NVFP4 instances. The checker uses the archived trials and
the frozen plain choice panel to verify the tokenized prompts.

```sh
python3 -m tests.plugins.native_paged_attention
bench=replays/benchmarks/native_stock
python3 "$bench/decode_turns.py" "$FP" "$BASE" "$CANDIDATE" turns.json
python "$bench/check_decode_turns.py" "$FP" plain.json
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_120f --default-stream per-thread \
    -Isrc/plugins/devices/cuda/native/include -Isrc/platform/native/include \
    -Isrc/plugins/llm/execution/native/include -DMUXRT_DENSE_CUBLAS \
    -I"$MUXRT_CUBLAS_ROOT/include" -Iextensions/dense-cuda \
    "$bench/attention_pack.cu" -ldl -o /tmp/attention-pack
/tmp/attention-pack
```
