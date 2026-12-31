# Long prefill matrix scheduling on SM120a

**Rejected for production.** On the 384 frozen development prompts,
correct answers fell from 245 to 234. Of the 39 changed answers, 18
were losses and seven were gains. Misses on questions answered correctly
by both [Flare passes](../gb206-replay/) rose from nine to twelve.
The [panel report](panel.json) compares with the frozen A16 control.
The holdout was excluded. Keep the current production dispatch.

This diagnostic combines three existing implementations under one
prefill policy on top of the [512-row workspace](../prefill-workspace/).
It uses the original mixed Qwen4 FP4-Local weights, checkpoint scales,
E4M3 KV and W4A16 expert plan on an RTX 5060 Ti. Both executables read
the [same plugin descriptor](../input-cache/inputs.json).

* For spans of at least 128 rows, use the [MXFP8 grid](../mx-span/)
  on aligned projections and [partitioned BF16 mixer](../mixer-stages/)
  with paired normalization. Choose partitions by grant size.
* For aligned 224-job capacity waves use [matrix projections](../routed-mma/)
  on both sides of the expert activation. Retain the existing batch
  threshold and skip optional gate repair.
* Keep single-token decode and the vocabulary head on their original
  paths. Repack the final query separately since the packed K/V
  activations cannot feed a scalar query directly.

The earlier mixer fixture used a narrow activation buffer that aliases
the wide up projection in the current layout above 256 rows. An initial
port produced nonfinite router values and was stopped. The archived
patch uses the dedicated bottleneck view. Only the corrected executable
is included in the measurements.

## Native stream with no tracing

Run the full 45 requests once per build in separate processes, control
first. Per length and round discard two warmups and measure the changing
prompt. Report medians across five rounds. First step covers the native
forward calls through host selection. Decode uses the next 15 steps.
These times exclude service transport and are not a comparison to Flare.

| Prompt tokens | First step ms, control / trial | Decode tokens/s | Faster first step | Same first ID | Same 16 IDs |
|---:|---:|---:|---:|---:|---:|
| 16 | 55.93 / 55.46 | 72.55 / 72.14 | 4/5 | 5/5 | 5/5 |
| 128 | 202.11 / 184.07 | 69.86 / 69.78 | 5/5 | 5/5 | 1/5 |
| 512 | 611.33 / 452.96 | 67.12 / 66.53 | 5/5 | 4/5 | 3/5 |

The [paired results](speed.json) show a 25.9% reduction at 512 tokens.
All five short runs preserved every winning score. Different histories
and cache contents can change the work even on identical short prompts.
The unchanged decode implementation saw different continuations on six
of the ten longer runs. Its rates cannot isolate a decode speed change.

## GPU activity

The instrumented worker reproduced the untraced trial IDs, scores and
expert cache counters for all 45 requests. The [activity summary](activity.json)
uses the same first-readout boundary as the [earlier capture](../prefill-workspace/).
The earlier capture included 45 other requests before this schedule.
These are separate profiles with different cache histories.

| 512 tokens, median ms | Earlier worker | Trial |
|---|---:|---:|
| MXFP8 including input packing | 205.56 | 44.91 |
| BF16 projections | 73.55 | 65.35 |
| Routed projections and reduction | 197.37 | 190.30 |
| Memory outside kernels | 32.43 | 40.66 |
| Entire window | 609.39 | 450.15 |

The largest difference is in MXFP8. Even with both expert matrix
launches active, routed work takes about half the trial kernel time.
The earlier isolated expert speedup does not transfer at that scale to
the current grouped worker. Individual medians do not add to the window.
Keep expert batching and accumulation separate in the next comparison.

## Reproduce

Use the same SM120a GPU, CUDA 13 toolkit, nlohmann/json header and CUPTI
installation. Set CUDA_HOME and CUPTI_ROOT. Use the unchanged checkpoint,
native layout and frozen development questions. The script builds from
the archived source, verifies the plugin and inputs, checks all model
shards before and after running, and removes its temporary files on exit.

```sh
bash check.sh
systemd-run --user --scope -p MemoryMax=20G -p MemorySwapMax=0 \
    bash replay.sh "$MODEL" "$LAYOUT" "$DEVELOPMENT"
```

The first command recomputes the stored summaries. The second compares
fresh winning IDs, scores and restore counters to the stored records
and emits new timings. No model weights are included in this directory.
