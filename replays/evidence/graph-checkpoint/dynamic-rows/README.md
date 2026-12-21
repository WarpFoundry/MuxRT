# Bounded symbolic rows with native replacements

AxonMill 5bec31e exported a BF16 matrix graph with a symbolic row count
to Torch and ONNX. A native region replaced two pointwise nodes. The
following projection stayed in the standard graph and changed the column
count from four to two. The two exports produced identical receipts.
See the [recorded outputs and deployment digests](results.json).

On one RTX 5060 Ti, each original and replacement ran 8, 1, 5, 2, 7, 3,
4, 6 and 1 rows through a reused stream. All 36 responses matched Torch
including shapes and values. Each replacement rejected zero elements,
a partial row and an extra row in separate processes. A second ABI fixture
which rejects only five rows failed inspection. A square transpose failed
the axis check even though its capacity shape was unchanged.

The memory host used the nativeop builder with the current graph Python
sources and a worker built by extensions/graph-cuda/build.sh for sm_120.
To reproduce from MuxRT, set HOST to that host, AXONMILL to the optimizer
checkout and WORK to a temporary directory. Use matching CUDA tools,
Torch and ONNX.

```sh
lib="$(dirname "$HOST")/../libexec/muxrt-graph"
nvcc -std=c++17 -arch=sm_120 -shared -Xcompiler -fPIC -I"$lib" \
  tests/fixtures/graph_operator/provider.cu -o "$WORK/demo.so"
MUXRT_TEST_GRAPH_WORKER="$lib/worker" MUXRT_TEST_GRAPH_LIBRARY="$WORK/demo.so" \
  python3 -Bm unittest builders.graph.test_row_range
(cd "$AXONMILL" && python3 -Bm tests.check_dynamic_rows "$HOST" "$WORK/demo.so")
```

The previous static native-region test also passed. A rebuilt ONNX
incremental decoder with 32-row prefill matched the three archived
[control sequences](../decoder-competition/README.md) on resume.
These checks do not measure throughput or arbitrary dynamic graph support.
