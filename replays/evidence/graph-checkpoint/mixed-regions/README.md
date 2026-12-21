# Optimizing both sides of a retained native call

AxonMill f05b8de generated [two equivalent imports](mixed.json) on one
RTX 5060 Ti. The Torch and ONNX graphs have a standard multiply and ReLU,
a custom call, another multiply and ReLU and a final residual addition.
Only the custom call uses a native library in the original. The [independent
replacement check](regions.json) confirms both frontends produced the same
candidate. The two offers consume n1–n2 and n4–n5. Node n3 remains opaque.
Both packages use the exact same library. This small BF16 fixture has no
learned weights and does not measure parity with a serving engine.

A [wrong implementation](rejected.json) failed before measurement. The
valid alternative passed exact output checks. Over both captures, process
orders and individual cases, its minimum original/candidate median latency
ratio was 1.004 on screening and 1.024 on holdout. Neither cleared 1.03.
The [policy](policy.json) kept the original with its library. After moving
both inputs and the build library away, the installed selector accepted
the published folder alone and all three holdout outputs matched PyTorch.
Each time sample covers the resident stream request through reply.

## Reproduction

Use an absolute WORK path to an empty directory, AXONMILL pointing to
the optimizer and HOST pointing to the native host with the CUDA probe
and updated builder installed. From MuxRT run

```sh
R=$PWD/replays/evidence/graph-checkpoint/region-selection
nvcc -std=c++17 -arch=sm_120 -shared -Xcompiler -fPIC -Iextensions/graph-cuda \
  tests/fixtures/graph_operator/provider.cu -o "$WORK/provider.so"
(cd "$AXONMILL" && python3 -Bm tests.check_mixed_regions \
  "$HOST" "$WORK" "$WORK/provider.so" "$R/screen.json")
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_regions \
  --muxrt "$HOST" --base "$WORK/onnx" --base "$WORK/pt2" \
  --candidate surrounding "$WORK/provider.so" fixtures.native_candidates:square \
  --candidate wrong "$WORK/provider.so" fixtures.native_candidates:incorrect \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 1 \
  --screen "$R/screen.json" --holdout "$R/holdout.json" --repeats 31 \
  --output "$WORK/final"
"$HOST" import --graph --select "$WORK/final/competition/policy.json" \
  "$WORK/final" --max-session-mib 1
```

For offline verification with the same optimizer, start in MuxRT.

```sh
D=$PWD/replays/evidence/graph-checkpoint/mixed-regions
for i in 0 1; do gzip -dc "$D/run-$i.json.gz" > "$WORK/run-$i.json"; done
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.select_regions "$WORK/run-0.json" \
  --repeat "$WORK/run-1.json" --max-session-mib 1 > "$WORK/recomputed.json")
cmp "$D/policy.json" "$WORK/recomputed.json"
```
