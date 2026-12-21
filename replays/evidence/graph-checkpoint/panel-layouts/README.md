# Whole-graph packing alternatives

RTX 5060 Ti, sm_120, CUDA 13, MuxRT b4cc36be. Keep the existing
hardware layout policy. Pooled client median ms for the next 15 tokens
after the first reply at 16 / 128 / 512 prompt tokens follows.

| Layout rule | SmolLM2 | Qwen3 |
| --- | --- | --- |
| Device default | 21.61 / 21.97 / 23.73 | 55.44 / 55.99 / 59.48 |
| Wide on contractions | 25.41 / 25.78 / 27.59 | 57.46 / 57.98 / 61.47 |
| Wide on all | 26.71 / 27.10 / 28.82 | 59.35 / 59.99 / 63.50 |
| Narrow where eligible | 21.60 / 21.97 / 23.78 | 55.42 / 56.02 / 59.51 |
| Wide on square matrices | 24.35 / 24.75 / 26.50 | 57.46 / 57.96 / 61.51 |

All 480 measured sequences matched the archived native IDs. A rule can
produce the default layout on some or all matrices. Keep this test
outside the product. No external engines were rerun.

For replay, apply probe.patch in a disposable copy of extensions/graph-cuda
using patch -p1. Compile the copy with the same build flags, changing only
the worker source path in build.sh. Install that worker in a private
decoder builder. Rebuild the [combined_contiguous plans](../direct-history-suite/)
at capacity 640 using the paired exports, 16 turns and inherited placement.
Name the four deployment directories WORK/{smol,qwen}-{onnx,pt2}.
From MuxRT run the following with absolute paths.

```sh
PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/panel-layouts/compare.py \
  "$WORK" "$HOST" "$SMOL" "$QWEN"
```

Use the ONNX order followed by the reverse Torch order. Each invocation
of the baseline harness discards six warmups before recording 24 responses.
