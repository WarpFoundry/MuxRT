# Mixed service with ordered offline transforms

Use AxonMill 5235692, its portable optimizer, the memory archives and
the standard exports from the [mixed comparison](../external-mixed/README.md).
Both migrated Torch captures matched their saved examples exactly.
Run from the MuxRT source root with absolute paths.

```sh
suite=.github/scripts/smoke-graph-suite.sh
steps="$AXONMILL/evidence/pipeline-mixed"
"$suite" memory "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" > fixed.json
"$suite" memory "$DIST" "$OPTIMIZER" "$EXPORTS" "$CHECKPOINT" \
  --pipeline "$steps/reduce.py" "$steps/bound.py" > pipeline.json
"$OPTIMIZER" verify-v1 pipeline.json --control fixed.json \
  --pipeline "$steps/reduce.py" "$steps/bound.py"
```

The [fixed run](fixed.json) and [pipeline run](pipeline.json) agree on
isolated and interleaved outputs for both frontends. Each ran four pairs per
frontend at 1,378 MiB combined resident usage. Decoder workspace went from
4,136,704 to 2,447,104 bytes per session. The denoiser kept the original
18 MiB reservation because the pipeline required 56 MiB. Reversing the
executables or replacing the selected ONNX plan digest with zeros failed
verification. This measures compatibility and reservations. It provides
no latency, quality or peak memory comparison against another engine.
