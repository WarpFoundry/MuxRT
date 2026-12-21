# Independent first-token checks and frozen answer replay

On one RTX 5060 Ti, AxonMill 042a3ae measured six plans from each of
two imports per BF16 checkpoint. The host came from decoder-memory-27138b8
with an updated MuxRT graph builder and locally rebuilt CUDA worker.
The reports identify the host, worker, device and weights.

The 16 unlabeled prompts in each checks.json are separate from both
[timing panels](../phase-providers/) and the 384 release questions.
All six plans matched the seed on the first IDs and ranked timing traces
on each import. The selector chose combined for SmolLM2 and original
for Qwen3. On the Qwen3 screen every alternative regressed at least one
first-token timing. Combined contiguous scored 0.9970 for first token and
1.0510 for decode relative to the seed. The two checks are independent.

Changing the first ID for combined in a temporary copy of the SmolLM2
Torch report disqualified it with `first_tokens` and selected
combined_contiguous. The archived reports are unmodified.

## Reproduce

Follow [joint history selection](../joint-history/) at capacity 640, adding
`--check-prompts "$HERE/$MODEL/checks.json"` to the measured decoder build.
HERE is this directory and MODEL is smol or qwen. Use the original question
panel for Qwen3. For SmolLM2 use the [converted panel](../bf16-suite/)
and append `--converted-labels /path/to/labels.json.gz` below.

```sh
python3 -m replays.benchmarks.graph_plan_quality --host "$HOST" --source "$CHECKPOINT" \
  --graph "$EXPORTS/decoder.onnx" --pair "$P" --panel "$PANEL"
```

The replay reconstructs the seed after selection. It verifies the seed
and both selected manifests, runs each in both question orders and
requires identical answers for all three. The checks are on individual
greedy predictions even when more than one answer gives the same total.

| Checkpoint | Seed | Selected ONNX | Selected Torch | Changed IDs |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 44/384 | 44/384 | 44/384 | 0 |
| Qwen3-0.6B | 86/384 | 86/384 | 86/384 | 0 |

Both seed answer arrays also match the MuxRT answers archived with
each [earlier reference comparison](../joint-history/) using the same
panel and weight digests. This includes the earlier combined contiguous
plan. The external engines were not rerun. The result narrows the
accuracy investigation to behavior already present in the seed. It
does not establish the cause or qualify either deployment.

## Replay selection without a GPU

Run from the AxonMill repository with HERE set as above.

```sh
for model in smol qwen; do
  r="$HERE/$model"
  python3 -m axonmill select-graph-v1 "$r/run-0.json.gz" --repeat "$r/run-1.json.gz" \
    --max-session-mib 512 --min-speedup 1 --check-prompts "$r/checks.json" \
    --verify-policy "$r/policy.json" >/dev/null || exit 1
done
```

Run 0 uses ONNX and run 1 uses Torch. The reports contain the timed
samples, ranked traces and first-token arrays. Each audit.json records
the later per-question answers separately from the comparison reports.
