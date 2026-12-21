# From measured plan to external qualification

Use a trusted MuxRT decoder-runtime and matching decoder-builder, a
standalone AxonMill optimizer and a BF16 checkpoint with the frozen
[384-question panel](../../agent-mix/channel/README.md#quality).
Run from MuxRT with absolute paths. Set VLLM and SGLANG to the Python
executables in the respective engine environments. Use an idle NVIDIA GPU.

```sh
PANELS="$PWD/replays/evidence/graph-checkpoint/phase-providers"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 512 --stream-turns 16 --max-session-mib 512 \
  --audit-weights --keep-exports --measure-plans "$PANELS/screen.json" \
  "$PANELS/holdout.json" --output "$PAIR"
python3 -Bm replays.benchmarks.graph_qualification --host "$HOST" \
  --optimizer "$OPTIMIZER" --source "$CHECKPOINT" --pair "$PAIR" \
  --panel "$PANEL" --vllm "$VLLM" --sglang "$SGLANG" --output "$REPORT"
```

The pair must come from the same optimizer binary. To check an earlier
build, pass `--verifier` with a newer AxonMill supporting `--selection`.
For a separate SGLang Python module directory add `--sglang-path`.
For a retokenized question panel supply `--converted-labels` as in
graph_quality. One shared parameter audit covers both imports. The runner
checks file contents against pair.json and repeats selection checks after
the captures. All four external reports must match the original plan,
host and GPU. Inspect decision.json for the external result. No deployment
is published. Exit 1 with a complete decision means neither promotion nor
release is permitted for this candidate.

## Reproduce the decision offline

```sh
D="$PWD/replays/evidence/graph-checkpoint/measured-qualification"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
status=0
"$VERIFIER" promote-decoder-v2 --labels "$LABELS" --selection measured "$D" \
  --details --candidate measured "$D/vllm-answers.json.gz" "$D/vllm-perf.json.gz" \
  "$D/sglang-answers.json.gz" "$D/sglang-perf.json.gz" > "$WORK/decision.json" || status=$?
test "$status" = 1
cmp "$D/decision.json" "$WORK/decision.json"
```

## Recorded result

Qwen3-0.6B, RTX 5060 Ti, single request, BF16, greedy, no pruning,
prefix reuse or speculation. MuxRT 39cb0399 with the packaged graph worker,
AxonMill 173762d for planning and c6875c3 for offline verification. Both
captures used the same installed pair and unchanged default stream profile.
The internal selection was `combined`. Both imports scored 86/384 and
each peer scored 87/384. The verifier returned 1 and selected no release.

Ratios are pooled reference latency divided by MuxRT latency at
16, 128 and 512 prompt tokens respectively. Decode covers the next 15 IDs.

| Reference | First token | Decode | Peak memory (MuxRT / reference) |
| --- | --- | --- | --- |
| vLLM 0.35.0 | 1.619 / 1.106 / 0.928 | 0.935 / 0.928 / 0.903 | 1634 / 1762 MiB |
| SGLang 1.0.0 | 1.496 / 1.026 / 0.876 | 0.891 / 0.908 / 0.864 | 1634 / 2358 MiB |

Both launch orders must pass separately. SGLang also missed first-token
parity at 128 in one order. This result measures one checkpoint. For
cross-model failures see the earlier [two-checkpoint suite](../bf16-suite/).
