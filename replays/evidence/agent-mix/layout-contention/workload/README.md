# Weighted BF16 layout calibration under contention

We ran host 065fa0ea and the two-session projection-preview dense worker
on one RTX 5060 Ti 16 GiB. The [replay](replay.json.gz) contains calibration
samples, selected layouts, output digests and per-batch timings. This
compares two MuxRT configurations. It does not compare against vLLM.

One cycle consists of a 512-token prompt generating four tokens and two
batches of two four-token prompts each generating 32 tokens. We run one
cycle of Qwen3-4B then eight cycles of Qwen3-0.6B, in that order, for
27 batches, 45 requests and 1188 output tokens per window. Both models
stay resident. Batches are sequential. Only requests within a batch run
concurrently. We used the same synthetic workload for calibration and
replay. There is no estimate of real arrival frequencies.

During resolution and replay a separate CUDA allocation left 12500 MiB
free before loading. Only one of the two initial upgrades fit. With no
calibration, model order gave 1296 MiB to gate-cache-18 on the 4B model.
With calibration, the planner assigned 636 MiB to row-cache-28 on the
0.6B model. Estimated total savings per window were 57.168 ms for 4B
and 298.320 ms for 0.6B, using each layout's isolated calibration.

We ran control, calibrated, calibrated, control with a fresh process
each time. One warmup of each batch shape per model preceded three
measured windows. All corresponding responses matched exactly across
all four services. Output equality here checks layout stability only.

| Mean summed time per window, ms | Control | Calibrated | Change |
| --- | ---: | ---: | ---: |
| Client batch duration | 3629.22 | 3390.66 | -6.57% |
| Host acceptance to last first output | 292.51 | 294.82 | +0.79% |
| Host remaining interval | 3317.70 | 3079.21 | -7.19% |
| 4B client duration | 1405.63 | 1462.99 | +4.08% |
| 0.6B client duration | 2223.60 | 1927.67 | -13.31% |

Fixed-work throughput improved 6.97% and 7.10% in the two paired
orders, 7.04% pooled. The 4B model lost its cache. Its slowdown and
the increase in aggregate first-output time remain visible. The
first-output and remaining intervals include host scheduling and
can overlap work from different requests. These results do not prove
a prefill improvement or a gain for each model.

## Reproduction

Use the [same device and package prerequisites](../README.md).
The fixture checks that the specified contention and layout change
actually occur. Each times_us entry stores three windows of 27 triples
in execution order. Each triple contains client duration, host time
through the last first output and the remaining host interval in
microseconds. Sum each column across six windows per configuration,
then divide by 6000 for the table. For model splits use the first
three triples and the last 24 respectively.

```sh
python tests/plugins/native_layout_workload.py "$CLI" "$BF" "$SMALL"
```
