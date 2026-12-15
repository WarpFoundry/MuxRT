# Long causal attention and rotary prefill on RTX 5060 Ti 16 GB

These tests use the rc41 host with the worker from 4e18df5e. Both Qwen3-4B
checkpoints use BF16 attention. The worker grew by 768 bytes over 201e28b2
while the resident reservations stayed at 11,293 MiB for BF16 and 5,728 MiB
for NVFP4. The implementation and launch thresholds are described in the
[dense plugin](../../../../extensions/dense-cuda/README.md#full-window-qwen3-4b-bf16).

## Isolating the two changes

The attention replay compared 1,306 cases against 73421e44 with shuffled
KV pages. Every BF16 output matched. Each attention.txt row gives the
two input lengths, starting offset and old and new median CUDA time in
ms for 36 launches. Each rotary.txt row gives the input length and old
and new median microseconds per launch over groups of 100. Both replays
alternate order and use 11 measured passes. Rotary prefill matched all
12,582,912 BF16 Q, K and V elements from the previous kernel. A separate
fixture also checked the new packed prefill against the four-stripe
decode calculation over both 1,024-token sessions.

In 13 interleaved cases the attention time fell by 2.15% to 10.05%.
The other nine cases kept the original block order. Their changes
ranged from 3.07% slower to 3.15% faster. Rotary time fell by 6.29%
to 43.57% in the nine cases. These CUDA timings isolate kernels and
do not predict whole-engine speedups.

The warm BF16 replay used four fresh processes in old, new, new, old
order. The old worker was 201e28b2. Each process discarded its first
pass. The median of 12 first-token latency sums for eight single prompts
of 511–960 tokens went from 1002.24 to 998.96 ms (0.33% lower). For eight
chat pairs the sum went from 416.66 to 416.02 ms (0.15% lower). First
tokens matched the archived controls. These small whole-engine changes
are sensitive to clock and timing noise.

## End-to-end measurements

Each precision uses identical checkpoint hashes and input IDs across
engines. The [vLLM 0.35.0 controls](../recipe-pairs/README.md) use
FlashAttention with FlashInfer available. Greedy generation uses 64
tokens per request, BF16 KV and 16-token pages, without speculative
decoding, prefix reuse or pruning. The KV allocation is 288 MiB. For
the paired mixed panel vLLM reserves one additional null block, so
both engines can use 128 writable pages. The single and paired mixed
runs cover the same 16 inputs from 1 to 960 tokens. The chat panel
uses eight separate pairs.

Rates are tokens/s. The table uses medians of three trials except
the two-trial NVFP4 single control. The cross-engine differences include
all preceding optimizations.

| Profile | MuxRT prefill | vLLM prefill | Gain | MuxRT decode | vLLM decode | Gain |
|---|---:|---:|---:|---:|---:|---:|
| BF16 chat | 5606.94 | 5435.62 | 3.15% | 105.87 | 96.41 | 9.81% |
| BF16 mixed | 6057.66 | 5872.85 | 3.15% | 104.61 | 95.25 | 9.82% |
| BF16 single | 5610.56 | 5215.44 | 7.58% | 53.73 | 48.32 | 11.19% |
| NVFP4 chat | 19359.91 | 15025.55 | 28.85% | 250.75 | 229.38 | 9.32% |
| NVFP4 mixed | 23460.31 | 21197.18 | 10.68% | 245.17 | 223.03 | 9.92% |
| NVFP4 single | 19991.01 | 16215.84 | 23.28% | 125.85 | 113.94 | 10.45% |

Each of the 64 measured requests or pairs had a higher median rate
in both phases than its archived control. Individual timings and first
token latencies are in the verifier output. The final pair of 960-token
requests took 306.50 vs 313.93 ms to first token in BF16 and 79.21 vs
82.17 ms in NVFP4. This is a finite test on one GPU. The vLLM controls
were collected in earlier sessions.

The two engines matched within each precision on all 384 MMLU-Pro
choices and all 32 short answers. They scored 137 and 28 in BF16,
132 and 24 in NVFP4. The NVFP4 checkpoint lost accuracy relative to
BF16 on these panels.

## Fresh packaged comparison on Chinese inventory lookup

The local rc42 Linux archive passed the release smoke test. Its SHA-256
was `7b50373090401c7a7de5304642f8264e76dcc574923fac8db3120dec597f77b6`.
After removing compiler temporary IDs the packaged worker matched the
one used in the timing tests.

A Chinese prompt lists 85 warehouse counts. Each query asks for one
count using digits alone. We tested 16 positions using the CLI template
and identical input IDs in fresh vLLM and MuxRT runs. Each engine
generated 64 tokens with greedy sampling and EOS ignored. Scoring
uses the text up to the first CLI stop token with surrounding whitespace
stripped. It must exactly match the three-digit field, including leading
zeros. Explanatory sentences receive no credit.

Both engines scored **13/16 in BF16** and **2/16 in NVFP4**. Every
64-token sequence matched within precision. For warehouse 39, both
BF16 runs returned 867 and both NVFP4 runs returned 367. The same
answers were observed with the rc42 CLI. This is a synthetic diagnostic
created after observing that failure. It includes the original example,
so it is unsuitable for estimating accuracy on unseen tasks. Use BF16
for exact lookup until a quantized checkpoint meets the quality target.

## Reproduction

Use local BF16 and NVFP4 recipe directories, the frozen BF16 MMLU-Pro
panel, and both CLI paths with their respective worker plugins. The final two
commands check the committed evidence on CPU.

```bash
INC=src/plugins/devices/cuda/native/include
T=replays/benchmarks/native_stock
work=$(mktemp -d)
git show 73421e44:"$INC/muxrt/bf16_span.cuh" > "$work/prior.cuh"
git show 73421e44:extensions/dense-cuda/full_window.cuh |
  sed -n '/^__global__ void coefficients/,/^__global__ void combine/{ /^__global__ void combine/!p; }' > "$work/prior_rotary.cuh"
for test in span_tiles window_rotary; do
  nvcc -std=c++17 -O3 -arch=sm_120 -I"$work" -I"$INC" -I"$INC/muxrt" "$T/$test.cu" -o "$work/$test"
done
"$work/span_tiles" --schedule
"$work/window_rotary"
python3 -m tests.plugins.native_paged_attention
python3 "$T/tail_replay.py" "$BF" "$BASE_BIN" "$NEW_BIN" "$work/tails.json"
# OM points to the vLLM Python interpreter. Put ninja and nvcc on PATH.
for model in "$BF" "$FP"; do
  python3 "$T/warehouse.py" "$model" "$work/stock.json"
  args=(--single-panel "$work/stock.json" --audit-config --repeats 1)
  python3 "$T/phase_bench.py" vllm "$OM" "$model" "$work/$(basename "$model")-ref.json" "${args[@]}" --vllm-block-size 16 --vllm-bf16-reduction observe
  python3 "$T/phase_bench.py" native "$RC42" "$model" "$work/$(basename "$model")-cli.json" "${args[@]}"
done
python3 "$T/check_long_grid.py" "$BF" "$FP" "$PANEL" --require-each
python3 "$T/check_warehouse.py" "$BF" "$FP"
```
