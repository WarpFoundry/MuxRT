# BF16 automatic calibration and external qualification

2026-12-22, RTX 5060 Ti. MuxRT 42a29ad0 and AxonMill 9f81434. The
suite returned 1. Neither deployment passed and no bundle was created.
All 12 pooled decode ratios are below one. The two importers agree on
each of the 384 answers per model. The peer-correct losses remain.

Ratios divide peer median latency by MuxRT median latency for 16, 128
and 512 prompt tokens, respectively. Higher is better. Both process orders
also have to pass independently. Lost counts peer-correct answers missed
by the native deployment. Correct and peak columns list MuxRT first.

| Checkpoint | Peer | Correct | Lost | First token | Next 15 | Peak MiB |
|---|---|---|---:|---|---|---|
| smol | vllm | 44 / 43 | 0 | 2.350 / 2.107 / 0.950 | 0.995 / 0.972 / 0.916 | 546 / 634 |
| smol | sglang | 44 / 44 | 1 | 2.427 / 2.191 / 1.108 | 0.872 / 0.915 / 0.860 | 546 / 1218 |
| qwen | vllm | 86 / 87 | 2 | 1.616 / 1.131 / 0.912 | 0.942 / 0.932 / 0.910 | 1474 / 1762 |
| qwen | sglang | 86 / 87 | 1 | 1.405 / 0.958 / 0.853 | 0.896 / 0.915 / 0.871 | 1474 / 2358 |

Compared with [the previous external run](../decoder-runtime-suite/),
SmolLM2 next-15 latency fell by 5.1% to 8.3% across the six matched
measurements. Qwen3 changed by less than 0.2%. These runs span multiple
worker changes, including the [session cache](../session-cache/).
They cannot isolate the effect of ranking. Replaying the new measurements
with the default ranking selects the same two plans.

Both builds profiled combined_contiguous. SmolLM2 added a ninth candidate
and selected calibrated. Qwen3 found no qualifying change and selected
combined_contiguous among eight candidates. Each trials.json.gz contains
the calibration report. An earlier attempt stopped on overlapping kernel
intervals. The final builds each obtained a valid recording on the first
attempt. No timing cache from the stopped attempt was reused.

## Reproduction

Build the sm_120 decoder builder and the decoder-only optimizer. Use the
same runtime host as the previous external run. Build the trusted CUPTI
collector from AxonMill graph_activity.cpp as in its prefix-plan guide.
For each checkpoint use a new output directory under PAIRS.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --decode-first \
  --calibrate-with "$COLLECTOR" --audit-weights --keep-exports --text \
  --output "$PAIRS/$NAME"
```

Run the [suite](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu)
with prebuilt pairs smol and qwen, the Qwen tokenizer as original,
a fresh bundle output, vLLM 0.35.0 and SGLang 1.0.0. For CPU-only
verification from the MuxRT root use the following.

```sh
D=replays/evidence/graph-checkpoint/live-calibration
rc=0
"$OPTIMIZER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```
