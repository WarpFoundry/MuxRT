# Single-session GPU phase costs

2026-12-22, MuxRT 267462ef, AxonMill 7187b81. One RTX 5060 Ti.
Use the selected plans from [live calibration](../live-calibration/) at
capacity 640. Follow the [worker comparison](../session-cache/) with
the control built for sm_120 and the candidate built with the patch from fractional.diff.gz
in a separate source tree. The change sets the persistence probability to
min(1, capacity / arena bytes) for sessions within the access window.
This is an experimental patch only. For the larger session the pooled
next-15 median slowed by 0.4%, 0.2% and 0.7%. The smaller session fits
the cache with either policy and changed by less than 0.1% in decode.
All timed token IDs matched across workers. Peaks stayed at 546 and 1474 MiB.

Profile the control independently using AxonMill graph_profile with the
collector compiled from graph_activity.cpp, --trace-copies,
--verify-projections, --decode-steps 15 and --prompt-tokens set per row.
Each profile uses four measured requests with sequential token IDs.
The paired worker runs use different prompts. The profiles record the
GPU label, not its UUID. No explicit copies occurred within the measured
phase spans. Host overhead outside those spans is unmeasured.

| Workload | Tokens | Projection share of prefill | Projection share of decode | Decode speed ratio if all GPU gaps vanished |
|---|---:|---:|---:|---:|
| smol | 16 | 81.4% | 76.3% | 1.062 |
| smol | 128 | 78.5% | 74.9% | 1.061 |
| smol | 512 | 69.9% | 69.4% | 1.056 |
| qwen | 16 | 90.6% | 87.6% | 1.028 |
| qwen | 128 | 87.8% | 87.4% | 1.021 |
| qwen | 512 | 74.7% | 82.1% | 1.020 |

The last column holds serialized kernel times fixed. It is a diagnostic
estimate only. No external engine timing or accuracy tests were repeated.
To reproduce the cost reports from AxonMill with Bash, set D to this
directory and WORK to a temporary directory.

```bash
set -e
for s in smol qwen; do
    for f in "$D/$s-"*.json.gz; do
        name=${f##*/}
        gzip -dc "$f" > "$WORK/${name%.gz}"
    done
    python3 -Bm axonmill.compilers.compare_stream_workers --reverse-second \
        "$WORK/$s-forward.json" "$WORK/$s-reverse.json" \
        --control-profiles "$WORK/$s-"{16,128,512}-verified.json | cmp - "$D/$s-cost.json"
done
```
