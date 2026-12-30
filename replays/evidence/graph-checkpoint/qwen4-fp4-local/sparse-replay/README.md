# Selective gate replay on RTX 5060 Ti

This experimental build reduced median first-token latency by 37.01 ms
at 512 tokens. All ten paired requests improved there. The two shorter
lengths split evenly. The default build is unchanged. The replay rule
uses an empirical error estimate and can miss rounding changes on new
inputs. This comparison only measures MuxRT builds.

## Scope and measurements

The mixed-MoE CUDA worker owns the existing wave scratch. During W4A16
prefill it groups up to eight jobs of the same expert for Tensor Core
gate and up projections. It reuses the existing BF16 input for both
projections when repeating a dot product in the original order. The
original down projection and single-token path stay in place. No
changes to the scheduler, external plan, checkpoint, scales, cache
allocation or worker protocol are required.

| Tokens | Device prefill ms | Client TTFT ms | Decode tokens/s | Lower TTFT | Median paired change ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 170.40 / 135.75 | 170.83 / 136.08 | 66.51 / 65.16 | 5/10 | −1.32 |
| 128 | 280.02 / 277.11 | 280.46 / 277.54 | 52.56 / 52.00 | 5/10 | −0.81 |
| 512 | 955.49 / 918.57 | 956.08 / 919.07 | 52.08 / 58.73 | 10/10 | −35.38 |

Entries show control / experimental medians across ten measurements per
length. The last column is the median of within-pair changes. At 512
tokens the median I/O stall varied from 73 to 171 ms across launches.
The 16-token path never ran replay. The spread in client latency there
and in decode rates cannot be attributed to this change.

In separate traces the 512-token prefill kernel sum fell from 834.60 to
798.94 ms. The replay kernel took 55.03 ms versus 103.31 ms for the
[previous aligned experiment](../routed-mma/). At 128 tokens the sum
fell from 209.98 to 208.68 ms.

## Calibration

A diagnostic build ran both projections, counted BF16 activation
differences, and always forwarded control values. This kept the same
input and routing decisions for both calculations in each layer. The
last layer processes only the readout row. Of 384 development prompts,
309 reached the 128-row threshold. Across 11,006,361,600 elements the
two raw paths disagreed 3,245,763 times.

For gate g, up u and a = SiLU(g), the estimated margin is a coefficient
times max(|g|) × |u| + max(|u|) × |a|, with the coefficient applied to
the entire sum. Maxima span 32 adjacent channels. Replay occurs when
the two endpoints around a × u round to different BF16 values.

| Coefficient in parts per million | Elements flagged | Missed changes |
|---:|---:|---:|
| 1 | 176,546,330 | 455 |
| 2 | 322,654,193 | 7 |
| 4 | 584,201,795 | 0 |
| 8 | 1,044,827,941 | 0 |

We selected four from the [seven measured settings](report.json)
before running the holdout. This is the smallest tested value with
no observed misses. The actual experimental stream then matched the
[control digest](../vocabulary-rounding/rows.sha256) across all
95,354,880 development vocabulary scores.

## Reproduction

From the repository root, build to separate directories. The flag is
limited to SM120. Use the same source checkpoint and AxonMill layout
for both workers.

```sh
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
p="$e/dynamic-preload/preload.json"
bash extensions/mixed-moe/build.sh "$CONTROL_PLUGINS" "$p"
bash extensions/mixed-moe/build.sh --experimental-gate-replay "$TRIAL_PLUGINS" "$p"
bash extensions/mixed-moe/check-experts.sh --experimental-gate-replay "$CHECKPOINT" "$LAYOUT"
bash "$e/sparse-replay/replay.sh" "$CHECKPOINT" "$LAYOUT" "$PLUGIN_JSON" "$DEVELOPMENT_JSON"
bash "$e/sparse-replay/check.sh"
```

Use the installed plugin descriptor and frozen panel from the
[controlled vocabulary comparison](../vocabulary-rounding/). The
replay script builds the counter instrumentation in a temporary tree
and checks the integrated path separately. The offline check validates
the archived counts and scores, rejects corrupted rows, recomputes
service medians and checks the recorded profile totals. The GPU
replay is needed to verify the full vocabulary digest.

For the [service protocol](../packed-scale/), use process order
paired1, base1, base2, paired2 with the same 18 GiB memory and 512 MiB
swap limits. Each process runs five rounds, two warmups and one
measurement per length. Capture the trace separately. All 180 service
requests and nine traced requests matched the control IDs and scores.
Scored resume matched at 16, 128, 512, 513 and 1,009 tokens. Both
integrated workers matched the binaries used in these measurements.
The stripped stream binaries also matched. GPU IDs are normalized.

The installed experimental worker reproduced all 768 control answers,
245/384 on development and 248/384 on holdout. Original file checks
passed before and after testing. The 20 questions answered correctly
by both [independent Flare passes](../gb206-replay/) and missed by
MuxRT are still missed. These results do not qualify the build for release.
