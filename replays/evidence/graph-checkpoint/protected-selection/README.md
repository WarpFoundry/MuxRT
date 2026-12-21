# Retaining a measured decoder plan during search

AxonMill 61bbe40, 2026-12-22. Use the physical graph IDs selected by
[the earlier uncalibrated suite](../decoder-runtime-suite/) because the
[terminal search](../terminal-search/) included the same plan family.
Both graphs were measured again in the terminal search. The old timings
and worker binaries are not reused. The separate live-calibration suite
contains a calibrated graph absent from the terminal search.

Replay the two decisions from this directory with a standalone decoder
optimizer and jq. Omit the protection argument and use the original
terminal-search policies to reproduce the previous selections.

```sh
set -e
for s in smol qwen; do
    graph=$(jq -r .selection.artifact.graph_sha256 "../decoder-runtime-suite/$s/build.json")
    "$OPTIMIZER" select-graph-v1 "../terminal-search/$s-run-0.json.gz" \
      --repeat "../terminal-search/$s-run-1.json.gz" --max-session-mib 128 \
      --min-speedup 1 --require-top-scores --protect-graph "$graph" \
      --verify-policy "$s.json"
done
```

Both selections retain combined_contiguous. The Qwen3 terminal plan had
won under balanced screening despite slower continuation than the
incumbent at all three prompt lengths. The guarded replay excludes this
candidate at screening. SmolLM2 retains its previous winner. A protected
plan must still pass the seed checks. This protocol can reject a challenger
for a small timing fluctuation, so it is optional and intended for
comparisons where preserving a specific incumbent matters.

No new vLLM or SGLang measurements were collected. Independent replay of
the original decoder-runtime-suite and live-calibration results reproduced
both negative decisions byte for byte.

## Fresh local build

The live directory contains a separate RTX 5060 Ti build for SmolLM2
with the MuxRT sm_120 worker. To reproduce, run

```sh
graph=$(jq -r .selection.artifact.graph_sha256 ../decoder-runtime-suite/smol/build.json)
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" --capacity 640 \
  --auto-tune --max-session-mib 128 --protect-graph "$graph" --audit-weights \
  --keep-exports --output "$PAIR"
"$OPTIMIZER" select-graph-v1 live/run-0.json.gz --repeat live/run-1.json.gz \
  --max-session-mib 128 --min-speedup 1 --protect-graph "$graph" --verify-policy live/policy.json
```

Both independent imports selected the same plan through paired measurement.
The qualification snapshot rejected a different requested graph ID and
matched before and after native replay. Both imports reproduced all 384
prior native answers from the live-calibration panel. This check did not
run the external engines or produce a release bundle.
