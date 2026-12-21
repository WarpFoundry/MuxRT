# Local checkpoint to native decoder

MuxRT c9990421, AxonMill e15b3c6, RTX 5060 Ti (sm_120), Linux x86_64.
Both checkpoints used the same optimizer executable, graph worker and
graph runtime. The builder contained no image model providers. The build
environment used PyTorch 2.14.0, Transformers 5.25.1, ONNX 1.24.0,
NumPy 2.3.5 and safetensors 0.8.0.

| Checkpoint | Paired execution | Parameters checked per import |
| --- | --- | ---: |
| SmolLM2-135M-Instruct | [small](small.json) | [272](small-onnx.json) |
| Qwen3-0.6B | [qwen](qwen.json) | [311](qwen-onnx.json) |

Build with `.github/scripts/package-release.sh "$VERSION" --graph-only`
and `.github/scripts/package-graph-builder.sh "$VERSION" --decoder-only`.
Set MUXRT_GRAPH_ARCH=sm_120 to match this GPU. Check both archives using
`.github/scripts/smoke-graph-builder.sh "$VERSION" --decoder-only`.
Unpack them together in a new directory. Build OPTIMIZER with
`python3 -m axonmill.compilers.build_optimizer "$OPTIMIZER"` from AxonMill.
From MuxRT, set HOST to the extracted bin/muxrt, CHECKPOINT to a trusted
local checkpoint and PAIR to a new destination.

```bash
set -eu
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 64 --keep-exports --output "$PAIR" --batch-size 2 \
  --max-sessions 3 --prefill-rows 16
python3 -m replays.benchmarks.graph_release "$HOST" "$OPTIMIZER" \
  "$PAIR/exports/decoder.onnx" "$PAIR/exports/decoder.pt2" --pair "$PAIR" \
  --prompt $(seq 1 17) --count 17 > "$PAIR/replay.json"
"$OPTIMIZER" verify-decoder-v1 "$PAIR/replay.json" --require-pair --require-prefix-replay
for f in onnx pt2
do
  python3 -I "$AXONMILL/axonmill/compilers/check_weights.py" "$CHECKPOINT" \
    "$PAIR/$f" > "$PAIR/$f-audit.json"
done
cmp "$PAIR/onnx-audit.json" "$PAIR/pt2-audit.json"
```

Both imports passed split prompt, continuation, repeated request and
fresh-prefix replay. ONNX and Torch audit files matched byte for byte.
For the [six-request comparison](native.json), extract just the runtime
to a separate directory. Use only its bin directory on PATH and feed
the jobs array as JSON Lines to both `muxrt run DEPLOY` and
`muxrt stream DEPLOY --reuse`. Sort scheduled replies by request ID.
All four sequences of replies matched per checkpoint. This checks service
and SDK outputs under a three-slot configuration. It does not measure
batch occupancy, task accuracy or speed relative to other engines.
