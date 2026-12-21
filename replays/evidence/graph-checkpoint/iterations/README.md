# Bounded BF16 feedback and opaque regions

AxonMill 339dae7 exported the same single step to Torch and ONNX.
Each step squares, rectifies and cyclically shifts 16 channels. The shift
makes an incorrect number of steps visible. Each request uses 1–12 rows
and 1–5 steps. The CUDA worker owns the output between steps.

The [CUDA replay](replay.json) used six requests and four session slots.
Both exports, before and after replacing the square and rectification
with the trusted native fixture, matched PyTorch exactly. Each deployment
recorded 11 reads of the previous output. Up to three requests shared
the downstream projection even with the custom library.

A separate timing run compared one and two sessions on the original graph
on an RTX 5060 Ti (595.112.07, sm_120). Each export ran both process
orders with seven measured passes per order after warmup. The worst
control/candidate ratios across groups, orders and exports were 0.756
for median latency and 0.317 for P95 on screen, 0.994 and 0.222 on
holdout. [Selection](policy.json) kept a single session. These measurements
test fallback on a small graph. They establish neither a native library
speedup nor parity with an external inference engine.

## Reproduction

Run from MuxRT with an installed HOST, absolute AXONMILL and empty WORK
directories, and the trusted LIBRARY from the [CUDA fixture](../dynamic-rows/README.md).

```sh
D="$PWD/replays/evidence/graph-checkpoint/iterations"
(cd "$AXONMILL" && python -m tests.check_iterations "$HOST" "$LIBRARY" &&
 python -c 'import sys,pathlib,tests.check_iterations as t; t.exports(pathlib.Path(sys.argv[1]))' "$WORK")
export PYTHONPATH="$AXONMILL"
python -m axonmill.compilers.compete_matrices --muxrt "$HOST" \
  --source "$WORK/input.onnx" --source "$WORK/input.pt2" \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 4 \
  --widths 1 2 --scheduler round-robin --row-range 1 12 --max-iterations 5 \
  --screen "$D/screen.json" --holdout "$D/holdout.json" --output "$WORK/winner" --repeats 7
```

Recompute the saved decision without running CUDA.

```sh
for i in 0 1; do gzip -dc "$D/run-$i.json.gz" > "$WORK/run-$i.json"; done
python -m axonmill.compilers.select_regions "$WORK/run-0.json" \
  --repeat "$WORK/run-1.json" --max-session-mib 4 > "$WORK/check.json"
cmp "$WORK/check.json" "$D/policy.json"
```
