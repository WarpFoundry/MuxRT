# Last input token as a separate prompt continuation

2026-12-22. Rebuilt the [direct history suite](../direct-history-suite/)
combined_contiguous plans with current sm_120 worker (MuxRT 0661e8e4 plus
the replay harness), the same decoder preview host and AxonMill f545ff2.
Used the original 640-token exports regenerated from local checkpoints,
the same 16-turn direct stream and the archived weight audits.
Both frontends reproduced the corresponding archived manifest digests.

Each row compares a normal prefill to a new request that acknowledges all
but the final input token before accepting that last token. This exercises
the public prompt continuation path, not a sampled decode step. Both
frontends produced byte-identical reports per checkpoint. Each .json.gz
contains one copy. The baseline token IDs matched all 384 archived answers
per checkpoint. All ordered top-eight scores matched after splitting.

| Workload | Top ties | Missed peer-correct row indices | Winner minus gold score |
| --- | ---: | --- | --- |
| SmolLM2-135M-Instruct | 54 | 217 | 0 |
| Qwen3-0.6B | 13 | 23, 105, 224 | 0, 1.25, 0.125 |

Every listed loss matched the other peer. The controls do not identify
the source of inter-engine differences. No peer was rerun. Keep both
quality gates and the normal lowest-ID tie break.

## Reproduction

Use the MuxRT checkout with absolute paths for HOST, SOURCE, PANEL, AXONMILL,
and PAIR containing onnx and pt2 deployments. Set S to smol or qwen.
Use graph_panel to convert the original panel for SmolLM2.
Run in Bash with a fresh temporary output directory WORK.

```bash
R="$PWD/replays/evidence/graph-checkpoint/direct-history-suite/$S"
L="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
extra=()
if [ "$S" = smol ]; then L="$R/labels.json.gz"; extra=(--converted-labels "$L"); fi
for fmt in onnx pt2; do
  python3 -m replays.benchmarks.graph_choice_replay "$HOST" "$PAIR/$fmt" "$SOURCE" \
    "$PANEL" "$R/weight-audit.json" "$R/vllm-answers.json.gz" "${extra[@]}" > "$WORK/$fmt.json"
done
cmp "$WORK/onnx.json" "$WORK/pt2.json"
(cd "$AXONMILL" && python3 -m axonmill.compilers.decoder_drift "$L" \
  "$R"/{vllm,sglang}-{answers,perf}.json.gz --split-trace "$WORK/onnx.json")
```

For CPU-only replay, use the archived compressed trace as --split-trace.
