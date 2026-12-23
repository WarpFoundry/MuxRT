# Comparing joint decode schedules

RTX 5060 Ti, BF16, capacity 640. Use the MuxRT 94ea4d53 installed
preview with the original ar-export-xstBZzRf worker and the AxonMill
0a69c03 decoder optimizer. Set D to this directory. Choose a new
output and report directory for each local checkpoint.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" "$OUTPUT" \
  --auto-tune 128 --strategy-file "$D/strategy.json" --decode-first \
  --event-trials --save-trials "$REPORTS"
python3 -B "$D/recheck.py" "$OPTIMIZER"
```

The native-only search kept the conservative calibrated plan on both
workloads. SmolLM2 had five candidates. The joint proposal duplicated
the conservative one and was skipped. Qwen3 had seven candidates,
including two joint alternatives. On the screen panel the weakest
decode speedup was 1.0884 for calibrated and 1.0877 for joint, relative
to the untuned original. On holdout these were 1.0889 and 1.0907.
The screen selects the winner and holdout checks it. This reversal
does not justify changing defaults.

Holdout medians in ms for 15 decode steps across both import formats,
two orders and seven repeats. These are internal comparisons only.

| Workload | Plan | 16 | 128 | 512 |
|---|---|---:|---:|---:|
| SmolLM2 | Combined | 19.936 | 20.367 | 22.125 |
| SmolLM2 | Calibrated | 18.888 | 19.282 | 21.044 |
| Qwen3 | Combined | 53.771 | 54.308 | 57.834 |
| Qwen3 | Calibrated | 53.641 | 54.156 | 57.654 |
| Qwen3 | Joint | 53.488 | 54.052 | 57.537 |

## Worker regression

Rebuild MuxRT 60427d00 with sm_120. Import each original ONNX and
Torch Export graph with its selected prefix plan, checking that
manifest and weights match the bundle. Replay the temporary deployments
using [the prompt segment runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/prompt-segments/replay.py).
The stream files compare the installed worker with the rebuilt one.
Both reproduced the same 32 IDs per prompt mode for each workload.
Timing here includes explicit one-token client turns. No new selection
or external qualification is claimed for the rebuilt worker.

The separate builders.graph.check_tuning regression passed at 64,
128, 192 and 256 features including restart and damaged records.
