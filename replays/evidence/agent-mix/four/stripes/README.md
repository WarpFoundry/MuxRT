# Interleaved SM120 NVFP4 decode tiles

Worker f59f349a adds an optional second view of attention output and
MLP down weights. Groups of 32 warps read adjacent 16 by 64 tiles at
each K step. The order of steps inside a warp, original FP4 codes and
scale bytes are unchanged. Prefill still uses the existing GEMM plans.
Both native builds use the same CLI and four-slot descriptor.

## Service rates

Use the [four-way workload](../README.md) with seed 408024 on RTX 5060 Ti.
Each engine reads the identical Qwen3-4B-NVFP4 files and raw prompt IDs,
with BF16 KV, 16-token pages, greedy selection, no prefix cache, no
pruning and no speculative decoding. Each native process warms a group,
then handles 16 bursts and 1008 shared four-way decode steps. Rates are
tokens per second. The two pairs reverse execution order. A separate
vLLM 0.35.0 process ran after native validation with a private copy of
the earlier tuned control cache.

| Process | Prefill | Decode | Client output | Correct /64 |
| --- | ---: | ---: | ---: | ---: |
| Previous A | 24064.24 | 472.25 | 428.44 | 31 |
| New A | 23620.88 | 483.98 | 436.56 | 31 |
| New B | 24226.63 | 484.25 | 438.54 | 31 |
| Previous B | 23788.14 | 471.92 | 427.41 | 31 |
| Fresh vLLM | 20666.20 | 462.72 | 418.37 | 30 |

Decode gained 2.48% and 2.61% versus the previous worker. Prefill
moved in both directions. The full runtime led this vLLM run by
14.30–17.23% in prefill and 4.59–4.65% in decode. Single-device,
single-stock-run comparisons depend on asynchronous grouping and the
timing boundaries described in the parent workload.

## Quality and capacity

All 16384 native IDs across the four distinct panels matched production.
The fresh comparison retained every stock success and gained lookup/15.
The [earlier stock captures](../stream/split/README.md) still matter.
The 256-item asynchronous comparison scored 146 versus 145 with two
lost items. Other stock runs on the first seed also gained lookup/25
and lookup/31. The combined gate remains open.

The four-slot resident grant increased from 5897 to 6580 MiB.
The [two-slot test](co-resident.json) selected the 6272 MiB full layout
alone and 4627 MiB QKV layout alongside BF16. Both models reproduced
their isolated 16-token outputs. The projection fixture checked all
four projection families over eight widths and four deterministic input
sets against cuBLASLt, including untouched padding.

## Reproduction

Build the previous paired readout and the new CUDA plugin with the
same CUDA 13 toolchain. Set max_sessions to 4 in both descriptors.
Use a fresh folder and the earlier private control cache. Use the
vLLM environment for the stock command. For the capacity check use
the unmodified two-slot descriptor and a temporary directory with
enough disk space to hold both models.

```sh
T=replays/benchmarks/native_stock
for run in old-a new-a new-b old-b; do
    case "$run" in old*) cli="$OLD" ;; new*) cli="$NEW" ;; esac
    python "$T/prefill_slice.py" "$FP" "$cli" "$OUT/Qwen3-4B-NVFP4-$run.json" --four --quality-seed 408024 --slice-ms 0
done
for seed in 2082451485 20261216 190731; do
    python "$T/prefill_slice.py" "$FP" "$NEW" "$OUT/$seed-new.json" --four --quality-seed "$seed" --slice-ms 0
done
python tests/plugins/native_auto_layout.py "$TWO" "$BF" "$FP" > "$OUT/co-resident.json"
cp -r "$PREVIOUS_GROUPS_DIR/cache-control" "$OUT/cache"
FLASHINFER_AUTOTUNE_CACHE_DIR="$OUT/cache" python "$T/staggered_vllm.py" "$FP" "$OUT/stock.json" --four --quality-seed 408024
python "$T/check_four_stripes.py" "$FP"
```

The last command audits archived gzip files here. It checks deployment
hashes, schedule, full token retention and both phase gains. It exits
nonzero for any missing stock success, including earlier captures.
