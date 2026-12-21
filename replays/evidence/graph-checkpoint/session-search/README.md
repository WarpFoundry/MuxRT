# Comparing session storage and prefill providers

RTX 5060 Ti, BF16, capacity 640, one session and 16 stream turns.
Each checkpoint used Torch Export and ONNX with the same checkpoint
and verified weights. AxonMill measured the original, combined replay
and reserved replay plans with native prefill and with shared cuBLAS
prefill from 128 rows. Protect the physical digest of the previous fast
build from [composed-suite](../composed-suite/).

Holdout peak MiB and pooled medians in milliseconds for first ID / next 15.
Each cell has seven repeats per order per import. A CPU build overlapped
part of the experiment. These trials compare internal options only.

| Workload | Replay storage and prefill | Peak | 16 | 128 | 512 |
|---|---|---:|---|---|---|
| SmolLM2 | dynamic, native | 546 | 2.194 / 19.918 | 2.532 / 20.279 | 6.859 / 22.057 |
| SmolLM2 | reserved, shared | 430 | 2.200 / 19.925 | 2.650 / 20.354 | 6.111 / 22.131 |
| Qwen3 | dynamic, native | 1474 | 4.602 / 53.835 | 7.411 / 54.361 | 18.635 / 57.886 |
| Qwen3 | reserved, shared | 1390 | 4.571 / 53.836 | 6.765 / 54.376 | 18.146 / 57.859 |

The combined storage and prefill change saved memory and shortened
512-token first-ID latency on both checkpoints. Some individual decode
orders regressed. Both selections retained combined_graph. No new
external qualification or labeled answer test was run.

## Replay

From the MuxRT checkout run the following with the standalone optimizer.

```sh
python3 -B replays/evidence/graph-checkpoint/session-search/recheck.py "$OPTIMIZER"
```

For fresh measurements set PREVIOUS to the corresponding build.json
from composed-suite. Use one new output directory per checkpoint.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --reserve-session \
  --linear-provider cublas-prefill-shared --linear-min-rows 128 \
  --protect-graph "$(jq -r .selection.artifact.graph_sha256 "$PREVIOUS")" \
  --audit-weights --output "$OUTPUT"
```

The measurements used the preview host from 27f83044 with the comparison
code from 935d57a7. The packaged worker and graph comparison module match
the measured files. AxonMill 6145435 replayed both decisions after a change
to avoid duplicate proposals with --include-default-plans, which was off
during these runs.
