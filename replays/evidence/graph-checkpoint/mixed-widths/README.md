# Decoder widths for mixed prompt lengths

MuxRT 9d59a6bf, AxonMill 43d32ce, BF16 on one RTX 5060 Ti. Kept four
session slots for widths 1, 2 and 4. Each panel in widths.json has four
synthetic requests. Times include prefill and generation of the entire
burst. Warm runs rotate the order of the three hosts over ten samples.

| Checkpoint | Timed import | Selected width | Lower of two median speedups over width 1 |
| --- | --- | ---: | ---: |
| SmolLM2-135M-Instruct | ONNX | 4 | 1.747 |
| Qwen3-0.6B | Torch | 4 | 1.691 |

Only one import per checkpoint was timed. Both selected packages passed
independent weight audit and reproduced both recorded output digests.
These internal throughput measurements do not test the external latency
or accuracy requirements.

## Reproduction

Run from MuxRT with the installed builder and decoder-only optimizer.
Use export_decoder with capacity 640. Set FIRST and SECOND to the two
absolute export paths in the order above and PAIR to a new directory.
Use a fresh optimizer output for each checkpoint.

```sh
D=replays/evidence/graph-checkpoint/mixed-widths
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$FIRST" --peer-graph "$SECOND" \
  --prefill-rows 128 --max-sessions 4 --max-session-mib 1024 \
  --measure-widths 2 4 --width-workloads "$D/widths.json" --output "$PAIR"
"$OPTIMIZER" audit-decoder-v1 "$CHECKPOINT" "$PAIR/onnx" --peer "$PAIR/pt2"
PYTHONPATH=. python3 -B "$D/replay.py" "$HOST" "$PAIR"
```

Recompute each archived decision without a GPU.

```sh
for name in smol qwen; do
  "$OPTIMIZER" select-decoder-width-v1 "$D/$name/width-report.json" \
    --max-session-mib 1024 | cmp - "$D/$name/width-policy.json"
done
```
