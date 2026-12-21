# One mapping per inspection round

Use the installed MuxRT graph importer and its matching worker with AxonMill
db2cd94. The host was built locally alongside the CUDA worker for sm_120.
The [decoder inputs](../../decoder-verification/README.md) use standard
Torch and ONNX graphs. The script takes unplanned base directories.

```sh
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -r -- "$tmp"' EXIT
  "$HOST" import --graph "$ONNX" "$tmp/onnx"
  "$HOST" import --graph "$PT" "$tmp/pt2"
  (cd "$AXONMILL" && python3 -Bm tests.check_plan_groups "$HOST" "$tmp/onnx" "$tmp/pt2")
  python3 -Bm replays.benchmarks.graph_history "$HOST" "$AXONMILL/axonmill/compilers/prefix.py"
)
```

[Decoder results](decoder.json) compare five single-plan invocations with
one grouped invocation of the same build. Each source runs both orders.
The timings include process startup, hashing, native inspection and JSON I/O.
They exclude initial import, candidate generation, publication and inference.
A separate batch-size-two check confirms the session contract. The replay
also inserts an invalid prefill width between two valid plans and requires
failure without a partial output file.

Four static scratch-packed plans and one adaptive proposal then compete
on workspace size. Each import selects two prefill rows and generates
198, 1, 520, 9531, matching its default control. This workload tests
correctness of selection and does not establish a recommended prefill size.

[History results](history.json) cover a separate graph with two consumers,
a 1 MiB budget and both incremental and full recomputation paths. The run
uses only the native host and probe on PATH during inference.
