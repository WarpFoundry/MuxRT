# Measured deployment of incremental graphs

AxonMill d563b76 and the installed memory host with the nativeop builder
ran on one RTX 5060 Ti, driver 595.112.07. We used the normalized BF16
ONNX and upgraded Torch exports from [decoder variants](../decoder-variants/README.md).
Each comparison ran nine repetitions per case in both process orders
after one full pass and at least 150 ms warmup. The original is a MuxRT
deployment in each comparison. These are internal comparisons only.

| Traffic | Choices | Published | Total session MiB |
| --- | --- | --- | ---: |
| [Resume](decoder-variants.json) | 32, 16, 8 prefill rows | 32 rows | 4 |
| [Bursts](burst-selection.json) | 1, 2, 4 slots | 2 slots | 8 |

Both smaller blocks regressed on first token or continuation. For bursts,
the minimum ratio of control to selected median whole-group elapsed time
on holdout was 1.361. The corresponding minimum P95 request completion
ratio was 1.466. Four slots failed the GPU peak gate. Sampling at 10 ms,
after warmup and at finish can miss transient allocations.

A separate uninterrupted stream matched each measured control response
on all holdout requests. The final code rebuilt all candidates, verified
their identities against these measurements and reproduced both policies
byte for byte. After temporary candidates were removed we reran the actual
resume and burst protocols against the published directories. All outputs
matched. The updated installed batch.py rejected budgets of 3 and 7 MiB
respectively and rejected the burst policy with interactive scheduling.

## Reproduction

Run from MuxRT with absolute paths for HOST, AXONMILL, EXPORTS and an
empty WORK directory. Use the same upgraded decoder.pt2 and decoder.onnx
as in the linked decoder comparison.

```bash
set -eu
for f in onnx pt2; do
  "$HOST" import --graph "$EXPORTS/decoder.$f" "$WORK/base-$f"
done
for mode in burst-selection decoder-variants; do
  r=replays/evidence/graph-checkpoint/$mode
  if [ "$mode" = burst-selection ]; then
    opts=(--widths 1 2 4 --scheduler round-robin --max-session-mib 16)
  else
    opts=(--blocks 32 16 8 --max-session-mib 4)
  fi
  PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.compete_decoder \
    --muxrt "$HOST" --base "$WORK/base-onnx" --base "$WORK/base-pt2" \
    --measure replays.benchmarks.graph_variants:compare --repeats 9 \
    --screen "$r/screen.json" --holdout "$r/holdout.json" \
    --output "$WORK/$mode" "${opts[@]}"
done
export MUXRT_POLICY=round-robin
d="$WORK/burst-selection"
"$HOST" import --graph --select "$d/competition/policy.json" "$d" --max-session-mib 16
```

Use the same scheduler for run. To reproduce just the decisions on CPU,
run from this evidence directory with AXONMILL and WORK set as above.

```bash
for mode in burst-selection decoder-variants; do
  cap=16
  if [ "$mode" = decoder-variants ]; then cap=4; fi
  for i in 0 1; do
    gzip -dc "$mode-$i.json.gz" > "$WORK/report-$i.json"
  done
  PYTHONPATH="$AXONMILL" python3 -Bm axonmill.compilers.select_regions \
    "$WORK/report-0.json" --repeat "$WORK/report-1.json" \
    --max-session-mib "$cap" > "$WORK/recomputed.json"
  cmp "$WORK/recomputed.json" "$mode.json"
done
```
