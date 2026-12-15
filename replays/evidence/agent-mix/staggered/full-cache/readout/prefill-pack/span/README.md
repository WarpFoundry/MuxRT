# Paired BF16 attention output on RTX 5060 Ti

The CUDA backend at ad115aa9 rounds each lane's two adjacent channels
with a single BF16 pair conversion and writes an aligned word. A guard
retains scalar writes for unaligned BF16 slices. The full-window
NVFP4 plan also uses this BF16 attention result before activation
packing. No checkpoint, allocation or scheduling policy changed.

## CUDA comparison

The scalar baseline is da4eee7a. With shuffled KV pages and both
single and paired inputs, all 1,306 BF16 comparisons matched. All
22 timed cases had lower median CUDA time, ranging from 3.19% to
24.15% lower. Each line in store.txt gives first and second prompt
lengths, prior context, then old and new milliseconds per 36 calls.
The test alternates order, drops the first pass and takes the median
of 11. The native pages fixture separately checks offset outputs with
guards and compares attention against a double precision reference.

## Service results

The [parent protocol](../README.md) defines the controls and timing
boundaries. Each standalone process discards a warmup then measures
five 960-token requests. Times below are median milliseconds from
acceptance to the first token. Each row uses fresh processes in order.

| Precision | Prior | Paired | Paired | Prior |
|---|---:|---:|---:|---:|
| BF16 | 151.934 | 151.257 | 151.154 | 151.977 |
| NVFP4 | 39.015 | 38.569 | 38.400 | 39.057 |

The staggered replay measured incoming input tokens/s and ongoing
output tokens/s with a new request arriving during generation.
Both include service overhead. These are individual runs of the
MuxRT CLI service and archived vLLM 0.35.0 async API controls.

| Precision | vLLM input / output | Prior input / output | Paired input / output |
|---|---:|---:|---:|
| BF16 | 4691.85 / 42.17 | 5304.31 / 48.03 | 5314.23 / 48.09 |
| NVFP4 | 16718.04 / 106.32 | 18980.96 / 118.16 | 19447.76 / 118.07 |

The output rates of both MuxRT versions were close. Timing responses
matched default vLLM. All 192 quality streams matched the previous
worker through all 64 tokens. BF16 retained all control successes.
NVFP4 still misses items solved by other controls. No small throughput
difference here establishes a gain on another device or workload.

## Reproduction

Use the parent CUDA 13 environment and run each binary alone.

```sh
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
work=$(mktemp -d)
git show "da4eee7a:$I/muxrt/bf16_span.cuh" > "$work/prior.cuh"
nvcc -O3 -std=c++17 -arch=sm_120f -I"$work" -I"$I" -I"$I/muxrt" "$T/span_tiles.cu" -o "$work/span"
"$work/span" --schedule
nvcc -O2 -std=c++17 -arch=native -I"$I" tests/fixtures/native_pages/bf16_prefill.cu -o "$work/pages"
"$work/pages"
python3 "$T/check_span_store.py" bf16 "$BF" --require-parity
python3 "$T/check_span_store.py" nvfp4 "$FP"
```

The last two commands check the committed service and kernel results.
Adding `--require-parity` to NVFP4 still exits with a quality failure.
