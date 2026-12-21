# Ranked prediction checks on RTX 5060 Ti

AxonMill 55766ad compared three BF16 plans using the [same prompts](../plan-competition)
with seven repeats, a 128 MiB session limit and a minimum speedup of 1.
Run 0 uses ONNX and run 1 uses torch.export. Each report contains three
plans, two panels, three prompts per panel and 17 predictions per prompt.
All 1,224 ranked lists across the four reports match their corresponding
control exactly. The additional prediction trace runs outside timing.

Both competitions selected combined. Holdout speedups relative to the
original MuxRT plan are shown below. These are internal measurements.
They do not establish parity with external engines or task accuracy.

| Checkpoint | First token | Continuation |
| --- | ---: | ---: |
| SmolLM2-135M-Instruct | 1.0295× | 1.0644× |
| Qwen3-0.6B | 1.0505× | 1.0374× |

From either checkpoint directory, verify the saved policy with the
AxonMill executable in TOOL.

```sh
"$TOOL" select-graph-v1 run-0.json.gz --repeat run-1.json.gz \
  --require-top-scores --min-speedup 1 --max-session-mib 128 \
  --verify-policy policy.json
```

For a negative control, a temporary copy of SmolLM2 run 1 reduced
`top_scores.combined.holdout[0][-1][-1][1]` by 0.125. Replaying with
that copy and without policy verification preserved all greedy IDs but
disqualified combined with `decode_scores`. The selector chose original.
