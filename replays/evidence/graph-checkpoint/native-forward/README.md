# Full native execution before incremental planning

RTX 5060 Ti, CUDA 13, BF16, 384 questions per checkpoint. Raw ONNX
and Torch Export imports use the same exports and checkpoint as
[bounded-prefill](../bounded-prefill/). Each input is right padded
with zeros to 640. Read the final real prompt position before padding.
The full graph has no prefix plan, generation policy or KV reuse.

| Checkpoint | Padded source vs PT2 winners changed | PT2 vs full native winners changed | Full native vs incremental top-eight rows changed | Correct padded / full native |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 0 | 5 | 0 | 45 / 44 |
| Qwen3-0.6B | 0 | 13 | 0 | 87 / 86 |

Both raw imports produced identical top-eight IDs and scores. A second
worker built with nvcc --fmad=false also reproduced every top-eight row.
The incremental control used the new diagnostic worker and the selected
ONNX manifest, verified in both question orders. Winners match the
earlier paired suite. These checks isolate differences already present
in full native evaluation. They do not identify the numerical cause or
verify longer generations. The default compiler flags stay unchanged.

## Reproduction

Run `python3 -B replays/evidence/graph-checkpoint/native-forward/recheck.py`.
For a fresh run build the graph worker with sm_120 and import each graph
directly without a plan. Audit the pair with AxonMill check_weights.
Set PANEL and LABELS to the checkpoint-specific files from the suite.
For the converted panel append --converted-labels "$LABELS".

```sh
python3 -Bm replays.benchmarks.graph_forward_scores "$HOST" "$CHECKPOINT" \
  "$PANEL" "$EXPORTS" "$AUDIT" "$ONNX_PACKAGE" "$PT2_PACKAGE" > forward.json
```

Use this file as --forward-trace for the capture fidelity command in
AxonMill docs/prefix-plan.md. The analysis report binds the five
external suite inputs and the decompressed forward trace. For the
alternate control repeat the forward command with only the worker
recompiled. For the incremental control import the ONNX graph with
the selected plan from trials.json.gz, bind the original direct_stream
and call graph_quality.run with scores=True and published_stream=True.
Store the ranked rows, manifest digest and worker digest in inc.json.gz.

The worker accepts trace_score_row only in measurement mode on a full
token graph. It reads back one row and sorts equal scores by token ID.
An uninstrumented worker, negative and fractional positions, boolean
positions and the first out-of-range position were rejected. Positions
0 and 639 succeeded. This readback is excluded from performance runs.
