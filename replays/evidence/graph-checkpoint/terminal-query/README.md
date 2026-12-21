# Last-query execution in a causal graph

MuxRT e9951df9, AxonMill 27d0f06, RTX 5060 Ti, sm_120, one BF16 session.
The existing decoder-preview-smol host ran the new builder and worker.
Each checkpoint used capacity 640 and twelve plans on each independent
import. The two additional plans narrow the final attention output to
one query and preserve K/V for all input rows. The measured selection
used decode-first ranking. SmolLM2 selected terminal_contiguous and
Qwen3 selected combined_contiguous. Neither selected the new plan.

Internal median milliseconds pool both importers, both panels and both
orders. Each cell lists results for 16, 128 and 512 prompt tokens.

| Checkpoint | Plan | First ID | Next 16 IDs |
|---|---|---|---|
| SmolLM2-135M-Instruct | terminal_contiguous | 2.185 / 2.518 / 6.781 | 23.033 / 23.424 / 25.352 |
| SmolLM2-135M-Instruct | terminal_query_contiguous | 2.217 / 2.515 / 6.760 | 23.033 / 23.443 / 25.345 |
| Qwen3-0.6B | terminal_contiguous | 4.584 / 7.338 / 18.361 | 59.156 / 59.763 / 63.512 |
| Qwen3-0.6B | terminal_query_contiguous | 4.569 / 7.323 / 18.210 | 59.125 / 59.776 / 63.490 |

Only prefill eliminates work. The small observed differences do not
establish a general speedup. The pair receipts describe selected plans.
Files with query in their name describe independent rebuilds of the
terminal_query_contiguous candidate. Their manifests match the measured
candidate. Both imports passed the weight audit and reproduced all 384
prior native answers per checkpoint from [direct-history-suite](../direct-history-suite/).
Neither external engine was rerun.

## Verification

Use the [paired export procedure](../direct-history-suite/) without
optional dispatch calibration. For the independent candidate use the
plan at .plans.terminal_query_contiguous from each trials file with
muxrt import --graph on both exports. Use the measured 16-turn
deploy.json and the [quality procedure](../event-trials/) on these
candidate packages. AxonMill d7482ac adds trace support and was used
for audit and selection replay.

From this directory replay the recorded selection with

```sh
set -e
for s in smol qwen; do
  "$OPTIMIZER" select-graph-v1 "$s-run-0.json.gz" --repeat "$s-run-1.json.gz" \
    --max-session-mib 128 --min-speedup 1 --require-top-scores --decode-first \
    --verify-policy "$s-policy.json"
done
```

From MuxRT run the [generation regression](generation.txt) with
`python3 -Bm builders.graph.check_generation "$HOST" "$WORKER" --optimizer "$AXONMILL/axonmill/compilers/prefix.py"`.
The prompt-tail case compares serial and mixed batches, partial pages,
prompt cuts and full diagnostics and rejects a narrowed state writer.
