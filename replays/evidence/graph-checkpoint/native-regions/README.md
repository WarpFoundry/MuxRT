# Two opaque CUDA regions in one static BF16 graph

On 2026-12-21, the installed memory host used the nativeop builder
archive (SHA-256 daac97188d5f8b6e1edc60ff9ba7c40fa37235bd23c0de8068535a29cb4b93a1).
The host was placed under the same installation root as the new builder.
AxonMill 87b5da7 produced the [comparison receipts](results.json).

To reproduce, set HOST to an installed binary with this builder and
AXONMILL to the independent optimizer checkout. Set ARCH for your CUDA GPU.
Run from the MuxRT source root with an empty temporary directory WORK.

```sh
include="$(dirname "$HOST")/../libexec/muxrt-graph"
nvcc -std=c++17 -arch="$ARCH" -shared -Xcompiler -fPIC -I"$include" \
  tests/fixtures/graph_operator/provider.cu -o "$WORK/demo.so"
(cd "$AXONMILL" && python3 -B -m tests.check_native_regions "$HOST" "$WORK/demo.so")
```

Both normalized graphs contained two Mul/Relu regions followed by a
weighted Mul. Two external calls replaced those regions. The final Mul
stayed in the regular graph. Each candidate matched its original on three
inputs using stream --reuse. The manifest, weights, worker and library
digests agreed across frontends. An unknown operation failed inspection.
An intentionally incorrect implementation loaded but failed replay.
Neither failed trial produced a deployment. Separate inspection probes
rejected ABI 2 and a two-input call to the unary fixture.

This small graph verifies integration only. No performance, decoder
or model quality claim follows from these results.

## Automatic discovery on both exports

Rerun the command above with AxonMill 2275ffd. Its integration test
calls native_regions with --provider tests.check_native_regions:square.
The offline provider matches repeated operands and a following consumer
in the normalized graph. The command writes the concrete plan before
MuxRT checks it. No node numbers are supplied by the provider.

The [new receipts](discovered.json) have identical region boundaries and
output digests to the manual plan for both frontends. The library was
rebuilt and its digest differs from the first run. The negative inspection
and replay checks still use the explicit region API. This validates
discovery on static BF16 graphs with known decompositions only.
