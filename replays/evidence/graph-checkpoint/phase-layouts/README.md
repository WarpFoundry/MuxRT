# Phase layout comparison

MuxRT 237034dd and AxonMill 6a15768, RTX 5060 Ti, CUDA 13. All plans run
the same single-request BF16 graphs with greedy feedback and no prefix reuse,
pruning or speculative decoding. The installed decoder-memory-27138b8 host
used the updated worker and builder. ONNX ran native then body, Torch export
ran body then native. The table pools 8 measurements per length per entry
point after warmup. Times are median milliseconds to first ID and from
first ID to the remaining 15. Peak memory is sampled in MiB.

| Checkpoint | Prompt | Native first / rest | Separate first / rest | Native / separate peak |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 16 | 2.233 / 22.452 | 1.897 / 22.199 | 546 / 622 |
| | 128 | 2.545 / 22.727 | 2.154 / 22.517 | 546 / 622 |
| | 512 | 6.887 / 25.336 | 5.787 / 25.054 | 546 / 622 |
| Qwen3-0.6B | 16 | 4.544 / 55.743 | 4.032 / 55.654 | 1474 / 1838 |
| | 128 | 7.342 / 56.281 | 5.849 / 56.296 | 1474 / 1838 |
| | 512 | 18.636 / 59.967 | 17.112 / 59.870 | 1474 / 1838 |

The *-body records use 90 and 84 extra weight buffers respectively.
The earlier smol and qwen records also compare shared rows and a prototype
that duplicated every independent matrix including the final projection.
That prototype peaked at 686 and 2126 MiB. All plans returned the same
16 IDs for each of the 24 measured prompts per checkpoint.

The *-quality records contain both imports on the frozen panel, repeated
in reverse order. Against [previous peer answers](../auto-tune-suite/),
SmolLM2 scored 44/384 and lost question index 217 against SGLang.
Qwen3 scored 86/384 and lost indices 23 and 105 against vLLM and 224
against SGLang. Both imports agreed. No fresh external timing comparison
was made. Increased peak memory blocks internal selection and quality
blocks release. The default stays native.

## Replay

From the MuxRT root, use a fresh temporary ROOT directory and set HOST,
OPTIMIZER, PANEL, QWEN and SMOL to absolute paths. For each NAME (smol or
qwen) set SOURCE to its checkpoint. Use the graph-release Python environment.

```bash
for PLAN in native body; do
  extra=()
  if [ "$PLAN" = body ]; then extra=(--linear-provider cublas-prefill-packed); fi
  "$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$SOURCE" \
    --capacity 640 --prefill-rows 512 --stream-turns 16 --compact-diagnostics \
    --pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary \
    --audit-weights "${extra[@]}" --output "$ROOT/$NAME-$PLAN"
done
D=replays/evidence/graph-checkpoint/phase-layouts
PYTHONPATH="$PWD" python3 "$D/replay.py" "$HOST" "$SOURCE" "$ROOT/$NAME" "$ROOT/$NAME-body.json"
```

After both pairs are ready, run
`PYTHONPATH="$PWD" python3 "$D/quality.py" "$HOST" "$PANEL" "$QWEN" "$SMOL" "$ROOT"`.
