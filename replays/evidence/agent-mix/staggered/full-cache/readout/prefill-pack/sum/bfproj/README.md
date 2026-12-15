# BF16 reduction policy at a fixed workspace size

The [workspace comparison](../README.md) found one output change
between prefill budgets on the RTX 5060 Ti. This experiment retains
the 4 MiB cuBLAS workspace. The private worker optionally sets
`CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION` for individual
BF16 GEMMs. It leaves the Tensor Core inputs, FP32 compute type,
BF16 outputs, attention implementation and checkpoint unchanged.
The deployed plugin retains its default math mode.

## Projection survey

We used the same BF16 data for each shape in two synthetic CUDA
runs. Each reference is a 1,024-row GEMM with zero workspace at
the corresponding math mode. Each tested call uses a prefix of the
same input rows. The first three columns of grid.txt and strict.txt
are output channels, reduction width and input rows. Next come the
workspace limit in KiB, the number of differing BF16 elements and
median microseconds per call across seven groups of ten launches.
These are repeated calls on warm buffers. They do not predict
end-to-end throughput.

| Projection | Default differences | FP32 reduction differences |
|---|---:|---:|
| QKV | 328389 | 0 |
| Attention output | 2124513 | 0 |
| Gate/up | 449066 | 0 |
| Down | 2498100 | 0 |

This table covers the 23 multirow sizes per projection at 4 MiB.
At 250 and 251 rows, only attention output and down differed from
the corresponding reference in default mode. Single-row GEMMs
differed in both modes by 11, 5, 40 and 18 elements respectively.
For a single token the full-window worker uses its own vector paths
for QKV, attention output and gate/up. Down can still use cuBLAS.
Smaller nonzero workspace allowances also had a few multirow
differences under FP32 reduction. These comparisons test shape
sensitivity, not the absolute accuracy of the 1,024-row result.

## Full reduction control

The worker marks QKV, attention output, gate/up and down with bits
1, 2, 4 and 8 respectively. Mask 15 forces full reductions at all
cuBLAS calls. It kept all 48 inventory responses stable across the
three budgets and two passes. As in the zero-workspace experiment,
only lookup/10 at 320 changed from 118 to 681. The target is 546.

We also disabled reduced BF16 matmul reductions in the vLLM 0.35.0
GPU worker. The worker reported the resolved setting as false in
both runs. The [staggered protocol](../../../../../README.md) checks
the same input tokens, files, GPU, greedy generation, BF16 KV, page
budget, two-request concurrency, prefix reuse and speculation settings.
Both engines produced the same timing streams and identical grades on
the original prompts, 28/32 short and 26/32 inventory. Incoming rates
include scheduling and time until the first token. Ongoing generation
includes contention. The units are tokens/s.

| Full reduction comparison | Incoming | Ongoing |
|---|---:|---:|
| vLLM async API | 4654.39 | 42.19 |
| Private MuxRT CLI service | 5137.04 | 47.81 |

The deployed worker measured 5314.23 and 48.09 under the default
policy in an earlier run. The full reduction option does not replace
the deployed worker or any prior vLLM control.

## Site isolation

Each row below used the same lookup/10 input. In a separate process
for each mask, the response repeated exactly in reverse budget order.

| Sites with full reductions | Unsplit | 128 | 320 |
|---|---:|---:|---:|
| None, QKV alone or gate/up alone | 681 | 681 | 118 |
| Attention output only | 681 | 118 | 118 |
| Down only, attention output plus down, or all | 681 | 681 | 681 |

The different 128-token result when changing only attention output
illustrates interaction between projections. None of the variants
solved the item. Single-site tests are diagnostic. They have no
equivalent per-projection vLLM policy in this comparison.

## Reproduction

Use the local CUDA 13 toolkit, tokenizers, Qwen3-4B directory BF,
CLI BIN and the vLLM environment from the parent replay. Run each
GPU process alone. Keep the vLLM compilation cache separate from
default-policy runs.

```sh
T=replays/benchmarks/native_stock
work=$(mktemp -d)
nvcc -std=c++17 -O3 --default-stream per-thread -arch=sm_120f -I"$MUXRT_CUBLAS_ROOT/include" -Xlinker "$MUXRT_CUBLAS_ROOT/lib/libcublas.so.13" "$T/bf16_workspace.cu" -o "$work/compare"
"$work/compare" > "$work/grid.txt"
"$work/compare" --strict > "$work/strict.txt"
python3 "$T/bf16_policy.py" "$BIN" "$work/worker"
probe="$work/worker/bin/muxrt"
python3 "$T/bf16_sites.py" "$probe" "$BF" "$work/sites.json"
export MUXRT_BF16_REDUCTIONS=15
python3 "$T/chunk_invariance.py" "$probe" "$BF" "$work/full.json" --require-invariance
python3 "$T/prefill_slice.py" "$BF" "$probe" "$work/bf16-timing-final.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$probe" "$work/bf16-quality-final.json" --staggered --mixed --slice-ms 0 --quality
export PYTHONPATH="$PWD/$T" VLLM_CACHE_ROOT="$work/cache"
"$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$work/bf16-vllm-0.json" --full-reduction
"$VLLM_PY" "$T/staggered_vllm.py" "$BF" "$work/bf16-quality-vllm-0.json" --quality --full-reduction
python3 "$T/check_bf16_policy.py" "$BF"
```

The last command checks committed receipts. The default vLLM audit
still requires the original worker reduction flag. A full-reduction
audit requires an explicit control directory and a false flag.

## Down-only follow-up

We repeated the 48-prompt sweep with mask 8. The change in lookup/10
disappeared, but original inventory item 55 became sensitive to the
budget. Without a split the answer was 541. At 128 and 320 the answer
became 041, which correctly preserved the leading zero. All remaining
responses matched the production worker. This does not give a
budget-independent fix. The comparison is diagnostic because only one
projection enforces FP32 reductions and the worker switches cuBLAS
math mode inside the request.

```sh
export MUXRT_BF16_REDUCTIONS=8
mkdir "$work/down"
python3 "$T/chunk_invariance.py" "$probe" "$BF" "$work/down/budget.json"
python3 "$T/prefill_slice.py" "$BF" "$probe" "$work/down/bf16-timing-final.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$BF" "$probe" "$work/down/bf16-quality-final.json" --staggered --mixed --slice-ms 0 --quality
```

Under the actual BF16 mixed budget of 256, both repetitions of
inventory item 55 still returned 541. The down-only trial solved
add/0, moving short accuracy to 29/32 while inventory remained at
26/32. Timing streams matched production. No inference path was
selected using these items.
