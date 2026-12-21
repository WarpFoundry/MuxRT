# External BF16 qualification after composing prefill and decode

2026-12-22. MuxRT ecb88958, installed preview host ar-FnxaNddp,
AxonMill 2f4afb0, RTX 5060 Ti, CUDA 13. One BF16 session, capacity 640,
16 direct turns. Both checkpoints measured 16 plans in two rounds with
the previous fixed preview protected. Both retained combined_graph.
The selected host, worker, manifest, prefix plan, deployment configuration
and weights match the corresponding [preview receipts](../protected-preview/).
The source exports were normalized independently via ONNX and Torch Export.
The timed path used ONNX. Both imports produced identical answers on
384 questions per checkpoint, matching the [previous suite](../step-suite/).

The cells show pooled peer latency divided by MuxRT latency at 16, 128
and 512 input tokens. Each comparison must also reach 1 in each launch
order. Lost counts questions the peer answered correctly that MuxRT missed.

| Checkpoint | Peer | First ID | Next 15 | Correct MuxRT / peer | Lost | Peak MiB MuxRT / peer |
|---|---|---|---|---|---:|---|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 2.347 / 2.025 / 0.918 | 1.035 / 1.014 / 0.951 | 44 / 43 | 0 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 2.307 / 1.959 / 1.038 | 0.913 / 0.951 / 0.891 | 44 / 44 | 1 | 546 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 1.552 / 1.045 / 0.907 | 0.973 / 0.968 / 0.941 | 86 / 87 | 2 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 1.403 / 0.965 / 0.849 | 0.923 / 0.942 / 0.898 | 86 / 87 | 1 | 1474 / 2358 |

First token passed 8 of 12 comparisons and decode passed 2 of 12.
Neither checkpoint qualified. The extra prompt plans did not improve
the protected plan consistently on short inputs and decode. Both
checkpoints still trail SGLang on all decode lengths and vLLM on both
phases for 512 tokens. The next cross-workload target is GPU execution
time within each step. Retain the answer and memory checks independently.

## Replay

Run from the MuxRT checkout with the standalone decoder optimizer. A
negative verdict returns 1 and must reproduce the report byte for byte.

```sh
D=replays/evidence/graph-checkpoint/composed-suite
rc=0
"$OPTIMIZER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```

To repeat on a CUDA host, build each pair under a fresh temporary root
with the corresponding name and checkpoint. Use the original Qwen3 panel.
Separate SGLang module paths can be passed via --sglang-path.

```sh
guard=$(jq -er .physical_plan_sha256 "$D/../protected-preview/$NAME/sources.json")
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --decode-first \
  --protect-graph "$guard" --audit-weights --keep-exports --output "$PAIRS/$NAME"
```

After both pairs are built, verify the selected artifact weight digests
against the preview receipts and run the comparison.

```sh
python3 -Bm replays.benchmarks.graph_suite --host "$HOST" --optimizer "$OPTIMIZER" \
  --pairs "$PAIRS" --original "$QWEN" --panel "$PANEL" \
  --workload smol "$SMOL" --workload qwen "$QWEN" \
  --vllm "$VLLM" --sglang "$SGLANG" --output "$REPORTS"
```
