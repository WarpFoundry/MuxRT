# NVFP4 down projection in 128-row tiles

This private worker tests whether the [compute-type reduction](../README.md)
can preserve generated tokens across prefill budgets. On an RTX 5060 Ti
with Qwen3-4B-NVFP4 it packs the entire gated activation before any
in-place write. Each down projection with more than two rows uses
consecutive calls of at most 128 rows. Each call starts on a complete
scale tile. The scale base follows the entire packed input, including
when the final tile is short. A separate plan key keeps one- and two-row
tails from changing decode plans. Workspace stays at 4 MiB.

## Results

The synthetic sweep compared 255,846,400 BF16 outputs with independently
computed full tiles. There were zero differences. It covers lengths 3
through 256, the last and first two rows around later tile boundaries
through 2048, and lengths 751, 796 and 960. The comparison checks
indexing, aliasing and reduction stability on identical data. Both
paths use the same arithmetic.

On 48 inventory prompts replayed in both directions, the previous
compute-type worker changed 29 responses across budgets. This worker
changed zero. The two workers agreed on all 48 at a limit of 128,
differed on 24 unsplit responses and differed on 29 at a limit of 320.
The deployed no-split worker already passed this stability check.

| Mixed arrivals | Original short | Original inventory | Independent short | Independent inventory |
|---|---:|---:|---:|---:|
| Deployed | 24/32 | 4/32 | 24/32 | 14/32 |
| Tiled | 24/32 | 8/32 | 29/32 | 11/32 |

The original inventory set repeats 16 questions. The tiled worker
lost add/1 on the original panel and lookup/6, lookup/9 and lookup/23
on the independent panel. All five timing streams first diverged from
vLLM at zero-based token 34 of the ongoing request. The 128-row limit
addresses budget sensitivity but fails accuracy and timing-stream
retention. Production keeps its existing reduction policy.

## Reproduction

Use the parent CUDA 13 environment, CLI BIN and checkpoint FP.

```sh
T=replays/benchmarks/native_stock
I=src/plugins/devices/cuda/native/include
work=$(mktemp -d)
python3 "$T/down_reduction.py" "$BIN" "$work/tile" --tile-rows
nvcc -std=c++17 -O3 --default-stream per-thread -arch=sm_120f -I"$MUXRT_CUBLAS_ROOT/include" -I"$work/tile/$I" "$T/down_tiles.cu" -ldl -o "$work/test"
"$work/test"
cli="$work/tile/bin/muxrt"
python3 "$T/chunk_invariance.py" "$cli" "$FP" "$work/budget.json" --require-invariance
python3 "$T/prefill_slice.py" "$FP" "$cli" "$work/timing.json" --staggered --mixed --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$cli" "$work/quality.json" --staggered --mixed --slice-ms 0 --quality
python3 "$T/prefill_slice.py" "$FP" "$cli" "$work/holdout.json" --staggered --mixed --slice-ms 0 --holdout
python3 "$T/check_down_tiles.py" "$FP"
```

The last command checks archived receipts and exits nonzero on the
observed differences.
