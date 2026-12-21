# Prompt transfer across logical KV pages

MuxRT c194b6ed and the updated worker, compiled for sm_120 with CUDA 13,
using the same installed decoder-memory-27138b8 host. RTX 5060 Ti, BF16
SmolLM2-135M-Instruct and Qwen3-0.6B. The 16-row KV page geometry stays
fixed. Each prompt block carries its own ID packet to the GPU.

Build each pair using AxonMill with the following decoder-v1 arguments.

```sh
--capacity 640 --prefill-rows 512 --stream-turns 16 --compact-diagnostics \
--pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary \
--audit-weights --keep-exports
```

Duplicate each deployment and replace only package/worker. Run from MuxRT
with CONTROL and NEW pointing to the corresponding deployment directories.

```sh
python3 -Bm replays.benchmarks.graph_baseline "$HOST" "$NEW" "$CHECKPOINT" \
  "$PAIR/weight-audit.json" --capacity 640 --screen-worker "$CONTROL"
```

The four screen reports contain two launches per worker in ABBA order.
All generated sequences matched across each sweep. Divide pooled median
control times by new times at 16, 128 and 512 prompt tokens.

| Checkpoint / frontend | First token | Following 15 |
| --- | --- | --- |
| SmolLM2 ONNX | 0.992 / 0.983 / 1.003 | 0.996 / 0.994 / 0.999 |
| SmolLM2 Torch | 0.966 / 0.999 / 1.002 | 1.001 / 1.000 / 0.996 |
| Qwen3 ONNX | 0.986 / 0.981 / 1.003 | 0.998 / 0.999 / 0.998 |
| Qwen3 Torch | 1.001 / 1.004 / 1.001 | 1.000 / 1.000 / 1.000 |

The independent [CUPTI procedure](../bf16-suite/) with AxonMill bac3374
at 512 prompt tokens and 15 decode steps measured 32 prompt gathers before
and one after. Mean gather time fell from 37.61 to 4.53 microseconds on
SmolLM2 and from 37.88 to 6.85 on Qwen3. End-to-end differences are small
and mixed. This internal screen does not establish external parity.

For the additional boundary check, use the lengths in boundaries.json,
token ID (163 * i + 11) modulo 40000 starting at i = 0 and four generated
IDs. Both updated frontends matched the original ONNX worker at all
17 lengths per checkpoint, including multi-block prompts and partial tails.
