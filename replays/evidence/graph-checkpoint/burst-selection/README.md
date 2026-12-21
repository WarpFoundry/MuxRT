# Grouped decoder replay

AxonMill 7b5b1cc selected two slots on an RTX 5060 Ti with driver
595.112.07. The installed memory host and nativeop graph builder with
this revision of graph/batch.py used the same BF16 decoder exports as
[the single-session run](../decoder-variants/README.md). Graph weights,
worker and deployment manifests matched across frontends at each width.

Each disjoint panel sends three simultaneous request groups of 4, 4 and 8
prompts, generating 8, 5 and 6 IDs per request respectively. Each process
warms up for a pass plus at least 150 ms before seven measured passes.
Ratios are the minimum control time divided by candidate time across
mixes, both launch orders and both frontends, calculated separately for
median whole-group time and nearest-rank P95 per-request completion.
Times include transport from the group write to the corresponding reply.

| Slots | Total session MiB | Peak MiB | Screen median | Screen P95 | Holdout median | Holdout P95 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4 | 514 | 1 | 1 | 1 | 1 |
| 2 | 8 | 514 | 1.465 | 1.464 | 1.453 | 1.498 |
| 4 | 16 | 546 | 2.470 | 2.363 | 2.474 | 2.503 |

Four slots failed the sampled peak gate. NVML process-group sampling
every 10 ms and at warmup and finish may miss shorter spikes. Separate
traces check actual grouped calls in both phases. This compares MuxRT
against itself under burst arrivals. It provides no external engine
baseline or evidence of isolated prefill or decode speedups.

## Reproduce

Run from MuxRT with AxonMill on PYTHONPATH, HOST pointing to muxrt,
and the exported decoder.onnx and decoder.pt2 in a fresh WORK directory.
Use the upgraded Torch archive described in the single-session run.

```sh
r=$PWD/replays/evidence/graph-checkpoint/burst-selection
export MUXRT_POLICY=round-robin
for f in onnx pt2; do
  "$HOST" import --graph "$WORK/decoder.$f" "$WORK/base-$f"
  for n in 1 2 4; do
    python3 -m axonmill.compilers.prefix "$WORK/base-$f" "$WORK/$f-$n" \
      --greedy --prefill-rows 32 --batch-size "$n" --muxrt "$HOST"
  done
  python3 -m replays.benchmarks.graph_variants --bursts round-robin \
    --host "$HOST" --base "$WORK/$f-1" --candidate two "$WORK/$f-2" \
    --candidate four "$WORK/$f-4" --screen "$r/screen.json" \
    --holdout "$r/holdout.json" --repeats 7 > "$WORK/$f.json"
done
python3 -m axonmill.compilers.select_regions "$WORK/onnx.json" \
  --repeat "$WORK/pt2.json" --max-session-mib 16 > "$WORK/policy.json"
"$HOST" import --graph --select "$WORK/policy.json" \
  "$WORK/onnx-1" "$WORK/onnx-2" "$WORK/onnx-4" --max-session-mib 16
```

For offline verification decompress the [ONNX](onnx.json.gz) and
[Torch](pt2.json.gz) reports into WORK and run only select_regions.
Compare with [the recorded policy](combined.json). Both frontends
also passed deployment selection with an 8 MiB cap and replayed all
holdout IDs identically to width one. A 7 MiB cap and a switch to
interactive each rejected this recorded selection.
