# Calibrated arrivals during long GPU turns

A native-chat release from 3c5e9d46 used the same two prewarmed BF16
workers, 7100 MiB pool and latency placement as the
[simultaneous arrivals](../shared-placement/README.md). We enabled
cooperative yield in both arms. The sole catalog difference was the short
model's 2983 us opening slack. No client priorities or deadlines were
specified. Each experiment used ABBA process order with one warmup and
eight measured bursts per process. Each row pools 16 measured bursts.

| Arrival | Hint | Mean short group ms | Mean long group ms | Short over 24 ms | Peak MiB |
|---|---|---:|---:|---:|---:|
| During prefill | Off | 40.566 | 70.992 | 16 | 6396 |
| During prefill | On | 24.811 | 71.704 | 16 | 6396 |
| During decode | Off | 24.946 | 256.474 | 16 | 6396 |
| During decode | On | 24.755 | 254.905 | 16 | 6396 |

Short time runs from the second client submission through the last
one-token response of four SmolLM2 requests. Long time runs from the
first submission through the last Qwen3 response. These intervals overlap.
GPU usage was sampled every 20 ms and may miss transients.

* Prefill used a single 960-token repeated prompt and eight output tokens.
  The client slept 4 ms before sending the short group. All 16 enabled
  traces show a yield publication, partial prefill with zero tokens,
  the short batch, resumed prefill and seven decode turns. Without the
  hint the first prefill finished before the short batch. Mean short
  time fell 38.8% while long time increased 1.0%.
* Decode used four 64-token streams. The second submission followed
  token 14, 20, 26, 32, 38, 44, 50 or 56 on all streams. Each long
  stream delivered one more token before the short group completed
  in both arms. This client observation cannot locate the exact start
  of a GPU kernel. There was no substantial latency benefit here.

Every generated token matched across all four processes in each experiment.
Neither experiment reached the 24 ms target. A calibrated waiting budget
cannot guarantee a sufficiently early worker boundary.

## Replay

For the archive use the final command alone from the repository root.
For fresh runs, prepare auto.json and noauto.json as in the linked
experiment with the original placement and calibration. Use the same
binary for both experiments. Set j to that directory and set cli, model
and sm to the binary and the two checkpoint directories respectively.

```bash
T=replays/benchmarks/native_stock
ext=extensions/dense-cuda
export MUXRT_CACHE="$j/cache" MUXRT_CPU_PLACEMENT=pair MUXRT_LOCAL_STORAGE=reference
export MUXRT_COOPERATIVE_YIELD=1
python "$T/prefill_handoff.py" "$cli" "$j" "$model" "$sm" "$j/prefill.json"
python "$T/shared_placement.py" "$cli" "$j/decode.json" --catalogs "$j/noauto.json" "$j/auto.json" --models "$model" "$sm" --profiles "$ext/qk-norm/plugin.json" "$ext/plain/plugin.json" --budget 7100 --seed 20261222 --compare-slack --during-decode
python "$T/check_prefill_handoff.py" replays/evidence/agent-mix/late-opening
```

For fresh measurements gzip both JSON files and point the checker at
their directory. It checks the recorded placement, all token IDs,
handoff order, stream boundaries, sampling and process order.
