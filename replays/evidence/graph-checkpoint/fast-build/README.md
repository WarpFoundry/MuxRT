# Default preview bundle comparison

AxonMill fcea69a, MuxRT worker 19aee598, installed preview host
ar-FnxaNddp, CUDA 13 on RTX 5060 Ti. Same host, worker, optimizer,
BF16 weights, tokenizer source, capacity 640, 512 prefill rows and 16
stream turns per checkpoint. Each build normalized ONNX and Torch Export
and deployed the ONNX package after checking the peer graph. New builds
passed relocated cold and warm text generation with only native binaries
on PATH. The new fixed plans match the selected [step suite](../step-suite/)
plans exactly. No new external comparison or accuracy panel.

ABBA process order, six warmups and 24 samples per process. Pooled
median client milliseconds for first token / next 15 tokens, and largest
sampled worker peak in MiB. All 192 measured sequences matched their
workload's original outputs. This measures the effect of the default
build choice, including graph rewrites and memory planning.

| Checkpoint | Build | Peak | 16 | 128 | 512 |
|---|---|---:|---|---|---|
| SmolLM2 | Original | 578 | 2.432 / 24.489 | 3.128 / 24.782 | 7.612 / 27.322 |
| SmolLM2 | Fast | 546 | 2.202 / 19.888 | 2.530 / 20.317 | 6.888 / 22.059 |
| Qwen3 | Original | 1634 | 4.858 / 58.617 | 8.230 / 59.209 | 20.234 / 62.905 |
| Qwen3 | Fast | 1474 | 4.600 / 53.720 | 7.338 / 54.293 | 18.560 / 57.822 |

Run from the MuxRT checkout. Use a fresh WORK directory per checkpoint.
The first command rechecks the archived results without a GPU.

```sh
D=replays/evidence/graph-checkpoint/fast-build
python3 -B "$D/recheck.py"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --prefill-rows 512 --stream-turns 16 --bundle-runtime \
  --audit-weights --output "$WORK/original"
"$(dirname "$HOST")/muxrt-build-decoder" "$OPTIMIZER" "$CHECKPOINT" "$WORK/fast"
PYTHONPATH=. python3 -B "$D/compare.py" "$CHECKPOINT" "$WORK/original" "$WORK/fast" "$WORK/result.json"
```
