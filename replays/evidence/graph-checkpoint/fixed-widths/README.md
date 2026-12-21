# Batch width at a fixed four-session limit

MuxRT 8dda2dd9 and AxonMill f263599. Local release host and graph builder
with CUDA sm_120 on an RTX 5060 Ti, SmolLM2-135M-Instruct BF16, capacity
160 tokens, default interactive scheduler. Both frontends produced
identical workers, weights and manifests at each width. Per-session
reservation was 6 MiB. All three widths reserve 24 MiB for sessions.

Median elapsed milliseconds to finish a burst of eight requests after
two warmups, measured ten times in rotating launch order. A generates
16 tokens per request and B generates eight. The [ONNX](onnx.json) and
[Torch](pt2.json) reports include exact input lengths, order, timings,
token digests, diagnostic score digests and per-workload binding widths.

| Import | Burst | Width 1 | Width 2 | Width 4 |
| --- | --- | ---: | ---: | ---: |
| ONNX | A | 249.889 | 156.377 | 76.796 |
| ONNX | B | 125.921 | 82.239 | 48.374 |
| Torch | A | 258.446 | 156.864 | 80.040 |
| Torch | B | 132.447 | 79.327 | 48.502 |

The [ONNX](onnx-preferred.json) and [Torch](pt2-preferred.json) policies
both chose width four. The weakest prefill linear node reached only three
requests at width four. Requiring both prefill and decode linear coverage
selected width two on [ONNX](onnx-shared.json) and [Torch](pt2-shared.json).
Both [width four](preferred-service.json) and [width two](shared-service.json)
passed cancellation, slot replacement and concurrent resume against
isolated controls. Changing the scheduler to round-robin or reducing the
local budget to 23 MiB caused selection to fail as expected.

These are within-engine burst times. They do not establish first-token
latency, single-stream decode throughput or parity with vLLM and SGLang.
The four-slot reservation excludes weights, execution overhead and the
additional model copies used during simultaneous candidate measurement.

## Reproduction

From MuxRT set absolute paths for HOST, AXONMILL, CHECKPOINT and an empty
WORK directory. Keep other GPU workloads idle. Use Bash.

```bash
unset MUXRT_POLICY EDGE_POLICY
python3 "$AXONMILL/axonmill/compilers/build_optimizer.py" "$WORK/optimizer"
python3 "$AXONMILL/axonmill/compilers/export_decoder.py" "$CHECKPOINT" "$WORK/export" --capacity 160
for f in onnx pt2; do
  "$HOST" import --graph "$WORK/export/decoder.$f" "$WORK/$f-base"
  python3 -I "$AXONMILL/axonmill/compilers/prefix.py" "$WORK/$f-base" "$WORK/$f-plan.json" \
    --greedy --prefill-rows 16
  for b in 1 2 4; do
    "$HOST" import --graph "$WORK/$f-base" "$WORK/$f-$b" --plan "$WORK/$f-plan.json" \
      --batch-size "$b" --max-sessions 4
  done
  "$HOST" import --graph --measure-widths "$WORK"/$f-{1,2,4} --fixed-sessions 4 > "$WORK/$f.json"
done
for mode in preferred shared; do
  args=()
  if [ "$mode" = shared ]; then args=(--require-shared prefill.linear decode.linear); fi
  dirs=()
  for f in onnx pt2; do
    policy="$WORK/$f-$mode.json"
    "$WORK/optimizer" select-decoder-width-v1 "$WORK/$f.json" --max-session-mib 24 "${args[@]}" > "$policy"
    selected=$("$HOST" import --graph --select "$policy" "$WORK"/$f-{1,2,4} --max-session-mib 24)
    dirs+=("$(dirname "$selected")")
  done
  python3 -m replays.benchmarks.graph_sessions "$HOST" "${dirs[@]}" > "$WORK/$mode-service.json"
done
```

The last check requires equal selected widths across the two imports.
Keep both reports if independent measurements select different widths.
