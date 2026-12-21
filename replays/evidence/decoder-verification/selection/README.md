# Selecting between the fixed and lower-workspace plans

Use the two [exports](../README.md) with the installed builder and AxonMill
decoder-v1. Build the original with no options and smaller with --feedback.
For each import run muxrt import --graph --measure with --decoder --repeats 7,
--base ORIGINAL and --candidate smaller TRIAL. The two JSON panels are arrays
of objects with token_ids. Use consecutive integers starting at 1 on screen
and 2 on holdout, with lengths 3, 8 and 16 in both. Each timed continuation
adds 16 tokens after the first. Each panel runs both launch orders.
Replay from this directory with the AxonMill 49464d3 portable optimizer.

```sh
"$OPTIMIZER" select-graph-v1 pt2.json.gz --repeat onnx.json.gz \
  --max-session-mib 2048 --min-speedup 1 --verify-policy parity.json
"$HOST" import --graph --select parity.json "$ORIGINAL" "$TRIAL" --max-session-mib 2048
```

Both installations of the plans resolved to the original deployment. Outputs
matched across imports and the sampled peak was 514 MiB in all runs. The
lower-workspace plan reached worst holdout ratios of 0.954 for first token
and 0.966 for the continuation. Neither meets parity. These short prompts
test installed plan selection only. External engine qualification is separate.
