# Fixed scratch cache experiment

2026-12-22, RTX 5060 Ti. MuxRT f6f0b214, AxonMill de06d42.
The worker change is experimental and excluded from production.
When a contiguous session exceeds the 20 MiB persisting L2 limit,
request persistence for its fixed scratch region if it fits. Qwen3
exercises the change with 8 MiB scratch in an 81,832,448 byte arena.
SmolLM2 keeps the existing whole-arena policy (18,723,328 bytes).

Ratios are pooled control median latency divided by candidate median
latency at 16, 128 and 512 prompt tokens. Peak memory did not change.
Generated IDs matched within each checkpoint across workers and orders.

| Model | First token | Next 15 |
|---|---|---|
| Qwen3-0.6B | 1.0030 / 0.9979 / 1.0002 | 1.0011 / 1.0001 / 0.9981 |
| SmolLM2-135M-Instruct | 1.0021 / 1.0009 / 1.0012 | 1.0009 / 0.9988 / 1.0004 |

These changes are comparable to variation on the unchanged path.
The screen flagged order-specific regressions. Neither a speed gain nor
a repeatable slowdown is established. No task accuracy or peer run was
performed. The control worker digest differs from the external run.

To reproduce, use the [session cache procedure](../session-cache/) with
the plans from [live calibration](../live-calibration/) selected by
`build.json` under `.selection.selected` for each checkpoint.
Build both workers with sm_120 from separate trees. Apply
`gzip -dc experiment.diff.gz | git apply -` only in the candidate tree.
Use the forward ONNX candidate and PT2 control, swapping roles in the
reverse measurement. Replay from this directory with a decoder-only
optimizer. Exit 1 means observed regressions and 2 means invalid data.

```sh
set -e
status=0
"$OPTIMIZER" screen-workers-v1 \
  --pair qwen-forward.json.gz qwen-reverse.json.gz \
  --pair smol-forward.json.gz smol-reverse.json.gz > "$WORK/result.json" || status=$?
test "$status" = 1
cmp "$WORK/result.json" screen.json
```
