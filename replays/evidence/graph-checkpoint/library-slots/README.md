# Two independently loaded libraries in one BF16 graph

AxonMill 2d34852 and MuxRT ran on one RTX 5060 Ti. Each library implements
operator ABI 1. Only the first accepts demo.square and only the second
accepts demo.surround. Both implement the same small test computation.
These cases verify dispatch, packaging and selection. They do not establish
general throughput or model quality.

Two distinct paths converged on identical package files.

* [Direct imports](two.json) of Torch and ONNX graphs bound three calls
  to slots 1, 0, 1 and kept a standard residual addition. Both matched
  PyTorch on all three holdout examples.
* [Region replacement](regions.json) used the same mixed exports as the
  [single-library check](../mixed-regions/README.md). It retained the
  middle call in slot 0 and replaced both neighboring regions with calls
  into slot 1. This independent replay used the holdout panel after selection.

[Screening](rejected.json) rejected an intentionally incorrect alternative.
The [policy](policy.json) selected the dual-library candidate. The minimum
control/candidate median time ratios over both process orders and both
captures were 1.04294 on screen and 1.03017 on holdout. The latter barely
clears the 1.03 threshold. These are request-to-reply measurements on tiny
matrices. They compare two graph implementations, not library loading speed.

With the original deployments and build libraries moved away, the installed
selector accepted the final package and all three holdout results matched
PyTorch. Removing the second packaged library invalidated the decision.
Reversing the input library order failed before packaging. A single-library
replacement using the first binary alone still passed its replay.

## Reproduce

Use absolute HOST, AXONMILL and empty WORK paths as in the mixed graph test.

```sh
R=$PWD/replays/evidence/graph-checkpoint/region-selection
build_fixture() {
  nvcc -std=c++17 -arch=sm_120 -shared -Xcompiler -fPIC \
    -Iextensions/graph-cuda tests/fixtures/graph_operator/provider.cu "$@"
}
build_fixture -o "$WORK/provider.so"
build_fixture '-DDEMO_OPERATION="demo.surround"' -o "$WORK/second.so"
(cd "$AXONMILL" && python3 -Bm tests.check_mixed_regions \
  "$HOST" "$WORK" "$WORK/provider.so" "$R/screen.json")
PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_regions \
  --muxrt "$HOST" --base "$WORK/onnx" --base "$WORK/pt2" \
  --candidate surrounding "$WORK/second.so" fixtures.native_candidates:surround \
  --candidate wrong "$WORK/second.so" fixtures.native_candidates:incorrect \
  --measure replays.benchmarks.graph_variants:compare --max-session-mib 1 \
  --screen "$R/screen.json" --holdout "$R/holdout.json" --repeats 31 \
  --output "$WORK/final"
(cd "$AXONMILL" && python3 -Bm tests.check_library_slots "$HOST" \
  "$WORK/provider.so" "$WORK/second.so" "$R/holdout.json")
```

Verify the recorded timing decision offline from MuxRT.

```sh
D=$PWD/replays/evidence/graph-checkpoint/library-slots
for i in 0 1; do gzip -dc "$D/run-$i.json.gz" > "$WORK/run-$i.json"; done
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.select_regions "$WORK/run-0.json" \
  --repeat "$WORK/run-1.json" --max-session-mib 1 > "$WORK/recomputed.json")
cmp "$D/policy.json" "$WORK/recomputed.json"
```
