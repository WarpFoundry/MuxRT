# Independent decode branches on CUDA

2026-12-22, RTX 5060 Ti, CUDA 13, BF16. MuxRT builder scripts 94ea4d53,
unchanged ar-export-xstBZzRf runtime and worker, AxonMill 79bc422.
Both installed builds passed the parameter audit and isolated cold and
warm generation. Qwen3 selected a plan with cuBLAS prefill. A previous
build failed when the isolated smoke test discarded LD_LIBRARY_PATH.
The test now carries the configured library path while excluding Python
from PATH.

Run for each local checkpoint with an unused deployment and report directory.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" "$OUTPUT" \
  --auto-tune 128 --strategy-file "$D/strategy.json" --decode-first \
  --event-trials --save-trials "$REPORTS"
python3 -B "$D/recheck.py" "$OPTIMIZER"
```

Set D to this directory. Recheck reads the archived reports. No previous
plan was protected in this comparison. Both workloads kept combined
projections. SmolLM2 chose calibrated out of 14 candidates. Qwen3 chose
combined_graph_reserved_bounded_prefill out of 10. For each workload the
four independent alternatives had matching sampled output hashes and
top scores with their combined controls on each import.

Median client milliseconds for 15 steps on the holdout panel, pooling
both imports, both orders and seven repeats. This table compares the
ordinary combined_graph plan and its independent sibling. The script
also reports the reserved and bounded variants.

| Graph | Plan | 16 | 128 | 512 |
|---|---|---:|---:|---:|
| SmolLM2 | Combined | 19.915 | 20.387 | 22.131 |
| SmolLM2 | Independent | 21.601 | 21.997 | 23.762 |
| Qwen3 | Combined | 53.796 | 54.332 | 57.882 |
| Qwen3 | Independent | 55.491 | 55.997 | 59.537 |

Keep this alternative opt-in. All four comparisons per workload favored
combined scheduling at all three lengths. The [external suite](../bounded-prefill/)
still governs release status. These internal trials do not measure
external engines or the frozen accuracy panel.
