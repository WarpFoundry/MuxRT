# Symbolic rows across custom call migration and native replacement

AxonMill dedcf50 generated a Torch export and an ONNX model containing
a custom square operation followed by a residual addition. An explicit
provider decomposed the call into standard operations and compared
examples at 1, 3 and 8 rows. Both MuxRT importers rejected widening the
range to 1–9 and accepted 1–8. The CUDA replay then used a separate
provider to replace the expanded region with a trusted shared library.

The [recorded results](replay.json) show identical package file hashes
across source formats for each execution strategy. Each of four deployments
served nine requests in a reused process, visiting every size from 1 to 8
and repeating the first-row size with different data. Requests used one
to three iterations. All 36 output shapes and values matched PyTorch.
The test uses four columns and no learned parameters. It checks conversion,
deployment and state handling. It does not measure model quality or speed.

Run from AxonMill with absolute paths to the MuxRT native-chat host,
its installed graph builder and the [CUDA test library](../../../../tests/fixtures/graph_operator/provider.cu).
The recorded run used an RTX 5060 Ti and sm_120.

```sh
python3 -Bm unittest tests.test_dynamic_operator tests.test_upgrade_onnx tests.test_upgrade_torch
python3 -Bm tests.check_dynamic_operator "$HOST" "$LIBRARY"
```
