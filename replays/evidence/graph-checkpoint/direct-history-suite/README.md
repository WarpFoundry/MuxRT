# Independent history layout trials and release check

2026-12-22. MuxRT ec1cac2c, AxonMill 7654e97, RTX 5060 Ti, sm_120,
BF16, one session. The decoder-preview-smol host ran the current builder
and worker. Both checkpoints used capacity 640 and the same automatic
search without optional CUPTI calibration. Each importer measured ten
plans in both orders. Both checkpoints selected combined_contiguous.
The independent trials compare logical histories after checking direct
extents. Shared routing still requires identical physical state contracts.

Fresh external runs used the ONNX package for timing and both imports
for quality. Ratios are peer median latency divided by MuxRT median
latency for 16, 128 and 512 input tokens. Higher is better. Lost counts
peer-correct answers absent from MuxRT on the same 384 questions.

| Checkpoint | Peer | First token | Next 15 | Correct MuxRT / peer | Lost | Peak MiB MuxRT / peer |
|---|---|---|---|---|---|---|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 2.283 / 2.094 / 0.902 | 0.954 / 0.936 / 0.885 | 44 / 43 | 0 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 2.324 / 2.067 / 1.082 | 0.843 / 0.879 / 0.823 | 44 / 44 | 1 | 546 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 1.676 / 1.094 / 0.932 | 0.941 / 0.934 / 0.913 | 86 / 87 | 2 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 1.449 / 0.968 / 0.866 | 0.895 / 0.914 / 0.872 | 86 / 87 | 1 | 1474 / 2358 |

Neither checkpoint qualified. Different plan searches and independent
external runs prevent attributing changes since earlier reports solely
to history allocation.

## Reproduction

Export each checkpoint with AxonMill export_decoder at capacity 640.
Use the decoder-only optimizer for each pair, then move its export
directory into the pair before running the [suite](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu)
with prebuilt pairs named smol and qwen and the original Qwen panel.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --auto-tune --max-session-mib 128 \
  --decode-first --output "$PAIR"
mv "$EXPORTS" "$PAIR/exports"
"$OPTIMIZER" audit-decoder-v1 "$CHECKPOINT" "$PAIR/onnx" --peer "$PAIR/pt2" > "$PAIR/weight-audit.json"
```

Recheck the archived reports from MuxRT without a GPU. Status 1 indicates
the expected negative qualification decision.

```sh
D=replays/evidence/graph-checkpoint/direct-history-suite
rc=0
"$OPTIMIZER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```
