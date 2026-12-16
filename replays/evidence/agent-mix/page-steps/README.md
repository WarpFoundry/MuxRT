# Register indexing for paged KV reads

The native split decode kernel loads 16 bytes per thread in a staging
step. A 16-token page with 128 BF16 channels needs 256 such vectors.
A group of four warps copies a page in two steps and a group of two
warps needs four steps. No step crosses a page boundary. Using the
unrolled step to select the page ID lets the compiler keep the eight
IDs in registers. The shared layout, dot products, reduction order and
page writes stay unchanged.

CUDA 13 on RTX 5060 Ti compiled the standalone four-warp partial
kernel with a 32-byte stack frame before and no stack frame after.
Register count increased from 253 to 255 per thread. Both used 32 KiB
shared memory with no spill stores or loads. This observation applies
to the standalone sm_120 binary. Other compiler versions can differ.

## Reproduction

Use the repository root, CUDA 13, the same PyTorch environment as the
[streaming client](../four/refresh/shared-client/README.md), an idle
RTX 5060 Ti, and the two checkpoint paths BF and FP. The kernel timing
test uses one synthetic graph of 36 attention calls on the same pools.
The test alternates order for 12 samples per arm, each averaging 12
replays. These timings exclude the rest of the model and reuse cache
lines more than a full decoder. The scalar output fixture checks the
attention calculation before NVFP4 packing.

```bash
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
OUT=$(mktemp -d)
mkdir -p "$OUT/base/muxrt"
git show d573cf07:"$I/muxrt/bf16_split.cuh" > "$OUT/base/muxrt/bf16_split.cuh"
for policy in fixed width; do
    flags=()
    if [[ $policy == fixed ]]; then flags=(-DMUXRT_BENCH_FIXED_EIGHT); fi
    for arm in base final; do
        nvcc -std=c++17 -O3 -arch=sm_120 -Xptxas=-v -shared -Xcompiler=-fPIC \
          "${flags[@]}" -I"$OUT/$arm" -I"$I/muxrt" -I"$I" "$T/split_decode.cu" -o "$OUT/$policy-$arm.so"
    done
    for test in wide sweep; do
        python "$T/time_split_decode.py" "$OUT/$policy-base.so" "$OUT/$policy-final.so" "--$test"
    done
done
nvcc -std=c++17 -O3 -arch=sm_120 -I"$I" tests/fixtures/native_pages/bf16_prefill.cu -o "$OUT/pages"
"$OUT/pages"
```

For service measurements use the same native CLI with the dense CUDA
plugin built before and after this change. BASE and NEW are separate
installations. The archived pair uses the d573cf07 source tree as
baseline. Only the CUDA header changed in the product. For each mode,
start the services separately in baseline, candidate, candidate,
baseline order. Each run performs one warmup and 16 measured bursts
of four requests with 64 output tokens each. The checker pins both
workers and requires full token identity against the previous native
streaming results. The archived checker accepts compressed JSON.

```bash
export PYTHONPATH="$PWD/$T"
for mode in bf16 nvfp4; do
    model=$BF
    if [[ $mode == nvfp4 ]]; then model=$FP; fi
    for tag in base new new-reverse base-reverse; do
        cli=$BASE
        if [[ $tag == new* ]]; then cli=$NEW; fi
        python "$T/client_burst.py" "$model" "$OUT/$mode-$tag.json" --binary "$cli" --stream
    done
done
python "$T/check_page_steps.py" replays/evidence/agent-mix/page-steps "$BF" "$FP"
```

## Results

Both partition policies passed the four-slot sweep. Each slot covered
all lengths 1 through 1024 with shuffled physical pages. Before running
each arm the fixture poisons the pending KV rows. It checks every cache
element against the expected update and compares all 16,777,216 FP32
output elements bitwise per policy. The native pages fixture also passed
with two and four query heads per KV head, including 4096-token contexts.

25 of 26 graph cases took less median time. With four requests at 1024
tokens, fixed-eight went from 1.2325 to 1.1783 ms and width-dependent
from 1.2103 to 1.1658 ms. Fixed-eight with lengths 15 and 124 took
0.88% longer. These percentages apply to the isolated graph only.

| Precision | First worker | Old decode tok/s | New decode tok/s | Change | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| BF16 | Old | 231.45 | 231.70 | +0.11% | −0.15 to +0.31% |
| BF16 | New | 231.25 | 231.49 | +0.10% | −0.08 to +0.29% |
| NVFP4 | Old | 476.95 | 489.59 | +2.65% | +0.66 to +5.26% |
| NVFP4 | New | 484.07 | 483.66 | −0.08% | −1.24 to +0.78% |

Every run reproduced all 4096 output IDs of the corresponding earlier
MuxRT build. The intervals resample bursts within each pair and cannot
account for drift between launches. The service results do not show a
consistent throughput gain. No external engine was rerun for this change.
