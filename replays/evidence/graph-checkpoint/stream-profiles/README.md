# Direct stream profiles on one GPU

AxonMill caefd9c measured the installed MuxRT host, graph importer and CUDA
worker with the same model package under three profiles. Each pair used
ONNX first and Torch second. The baseline inherited CPU placement and
requested one turn. The alternatives requested up to 16 turns, either
inheriting placement or using the host's pair policy. Runs cover both
launch orders with separate screening and holdout inputs.

Build a single-session base for each frontend. For matrix use the exports
from AxonMill tests.check_iterations with --row-range 1 12 --max-iterations 49.
For decoder use the fixed [decoder exports](../../decoder-verification/README.md).
Run from the corresponding evidence subdirectory with absolute binary,
base and destination paths. Use --repeats 31 for matrix and replace this
with --decoder --repeats 9 for decoder.

```sh
"$TOOL" compete-streams-v1 --muxrt "$HOST" --base "$ONNX" --base "$TORCH" \
  --profile grouped 16 inherit --profile pair 16 pair --output "$DEST" \
  --screen screen.json --holdout holdout.json --max-session-mib 128 --repeats 31
"$TOOL" select-graph-v1 run-0.json.gz --repeat run-1.json.gz \
  --min-speedup 1 --max-session-mib 128 --verify-policy policy.json
```

Only the second command replays the archived policy. The captured deploy.json
files illustrate the selected settings and require the corresponding package.

On the matrix panel, pair achieved minimum baseline/candidate median latency
ratios of 1.422 on screen and 1.086 on holdout. The grouped alternative with
inherited placement regressed. On the decoder holdout, pair improved decode
to 1.087 but first-token latency reached only 0.962. The default won.
These are internal comparisons on small workloads, not external qualification.

The installed selector accepted both winners and rejected edits to the turn
limit. With only the native binary directory on PATH the matrix stream used
two CPUs by default. Explicit compact and inherit overrides used one and
twenty CPUs respectively with unchanged outputs. The SDK fixture separately
checks grouped command dispatch, single-step CLI override and traced execution.
