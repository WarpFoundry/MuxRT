# NVFP4 prefill projection order on SM120

This diagnostic reverses the order of 16-channel groups along the
reduction dimension of the attention output projection (4,096 inputs)
and MLP down projection (9,728 inputs). Both operands move together,
including their E4M3 scales. Each real-valued dot product is unchanged.
The inputs were packed once. The second GEMM uses the same cuBLASLt plan,
shape and alpha. A private scratch allocation holds the permuted operands
and output. The extra work precludes any throughput inference.

The [paired setup](../README.md) uses Qwen3-4B-NVFP4 and the same two
quality panels and six vLLM 0.35.0 controls. All four workers are the
same binary with a different substitution mask. The probe runs on span
dispatches, including an ongoing decode row if the dispatch also contains
prefill. Pure decode kernels are unchanged. The observer keeps production
values and reproduces all 8,192 release tokens. Each other arm consumes
the alternative BF16 result at the selected sites before normalization
and addition to the residual stream.

## Local differences on the observer trajectory

Counts include one warmup pair per panel. The regular dispatch traces
exclude warmup. The checker accepts a combined warmup admission or a
separate short prompt followed by a shared prefill. It validates the
row totals including compact terminal projections in all 36 layers.
Each site compares 4,639,528,960 BF16 elements across both panels.

| Projection | Different outputs | Different FP32 sums | Different sums rounded to BF16 | Rounded differences in layers 0–4 |
|---|---:|---:|---:|---:|
| Attention output | 1,684 | 1,615 | 355 | 10 |
| MLP down | 72,901 | 71,297 | 30,319 | 30,235 |

The attention addition uses a BF16-rounded incoming residual. The down
addition uses the unrounded residual. Both comparisons also round the
result to BF16 for diagnosis. That conversion is hypothetical where the
live path keeps FP32. These local differences do not identify which
layer caused any particular answer to change. The attention differences
after rounding were largest in layers 13, 7 and 9. Down differences
were concentrated in layers 1, 3 and 2. Layer numbers start at zero.

## Graded requests

The first change is classified by its position relative to the first
shared stop. Later changes include a changed stop. Differences only
after a shared stop do not affect grading. Unchanged streams are omitted
from the three change columns. Repeated original inventory prompts count
twice in totals and once in the list of unique IDs.

| Panel | Mask | Reversed | Correct / 64 | First token | Later | Only after stop |
|---|---:|---|---:|---:|---:|---:|
| Original | 0 | Neither | 28 | 0 | 0 | 0 |
| Original | 1 | Attention | 26 | 6 | 9 | 28 |
| Original | 2 | Down | 31 | 20 | 5 | 39 |
| Original | 3 | Both | 30 | 25 | 9 | 30 |
| Independent | 0 | Neither | 38 | 0 | 0 | 0 |
| Independent | 1 | Attention | 38 | 5 | 7 | 23 |
| Independent | 2 | Down | 39 | 14 | 9 | 40 |
| Independent | 3 | Both | 39 | 16 | 7 | 40 |

Down alone recovered original lookup 5 but lost add/1 and independent
lookups 9 and 28. Reversing both recovered original lookups 5 and 35.
All four arms missed original lookup 25, add/6 and independent lookups
2 and 27. The six-control retention test failed for every alternative.
No group permutation is enabled in the release.

## Reproduction

Use the CUDA 13 environment of the parent replay. Set BIN to the
extracted math-preview CLI and FP to the local NVFP4 checkpoint. The
standalone CUDA test compares each copied group and scale with a host
reconstruction and checks unused scale padding. It covers both input
widths at 11 row counts, including the 2,560-row weight matrices.

```sh
T=replays/benchmarks/native_stock
d=$(mktemp -d)
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -gencode arch=compute_120f,code=compute_120f \
    -DMUXRT_SM120_FP4 -DMUXRT_DENSE_CUBLAS -I"$MUXRT_CUBLAS_ROOT/include" \
    -Isrc/platform/native/include -Isrc/plugins/llm/execution/native/include \
    -Isrc/plugins/devices/cuda/native/include -Iextensions/dense-cuda \
    "$T/pack_order.cu" -ldl -o "$d/compare"
"$d/compare"
python3 "$T/pack_order.py" "$BIN" "$d/probe"
for mask in 0 1 2 3; do
    for arm in quality holdout; do
        out="$d/$mask"
        if [ "$arm" = holdout ]; then out="$out/holdout"; fi
        mkdir -p "$out"
        MUXRT_ORDER="$mask" MUXRT_ORDER_LOG="$out/order.json" python3 "$T/prefill_slice.py" "$FP" "$d/probe/bin/muxrt" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$arm"
    done
done
python3 "$T/check_pack_order.py" "$FP"
```

The last command audits archived runs. The four bits per changed grade
follow mask order. The checker returns nonzero if any candidate misses
a previously correct release or control answer.
