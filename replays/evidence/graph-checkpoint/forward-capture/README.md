# Original forward to paired BF16 inference

AxonMill a57d46c captured the evaluation forward, normalized its ATen graph
and wrote both standard ONNX and Torch Export. MuxRT used the installed
decoder-memory-27138b8 host with the graph worker and builder updates
through 470bb1a6 on one RTX 5060 Ti. The host and worker were frozen
before the branched module was written. All three pair receipts identify
the same binaries. Checkpoint rebuilds matched the measured deployment
files and weight audits byte for byte.

## A separate branch

[The example](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/graph-checkpoint/forward-capture/branch.py) constructs a two-layer causal core with an extra
gated residual path and independent readout. The outer module exposes no
model family. Both native imports returned the [same 32 generated IDs](branch.json)
as full-prefix recomputation with the original CPU model, including
requests crossing the 16-row prefill boundary. This exercises direct
native execution. It does not certify a particular service concurrency level.

From the AxonMill checkout, use a trusted environment with the export
dependencies and set D to this directory's absolute path.

```sh
PYTHONPATH="$PWD" python3 "$D/branch.py" "$HOST" "$ROOT/branch"
```

## Frozen choice panel

From the MuxRT checkout set QWEN and SMOL to the two local checkpoints,
PANEL to the original prefix panel, and ROOT to a fresh scratch directory.
Use a standalone AxonMill optimizer. Build each pair using the corresponding
SOURCE and NAME (smol or qwen), then run quality.py once for both pairs.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --checkpoint "$SOURCE" --capacity 640 \
  --prefill-rows 512 --stream-turns 16 --compact-diagnostics --audit-weights \
  --pair-projections --parallel-linear --fuse-residual-rms --fuse-rms-rotary \
  --output "$ROOT/$NAME-body"
PYTHONPATH="$PWD" python3 "$D/quality.py" "$HOST" "$PANEL" "$QWEN" "$SMOL" "$ROOT"
```

The control uses uncached Transformers eager attention on GPU in BF16.
Both native frontends agreed in both question orders. Their 384 answers
per checkpoint matched the previous [native captures](../auto-tune-suite/).
Peer comparisons use that suite's recorded answers.

| Checkpoint | Parameters audited | Native correct | Eager correct | Different IDs vs eager | Correct only on peer relative to native |
|---|---:|---:|---:|---:|---|
| SmolLM2-135M-Instruct | 272 | 44 | 43 | 8 | SGLang 217 |
| Qwen3-0.6B | 311 | 86 | 84 | 20 | vLLM 23 and 105, SGLang 224 |

The eager control also missed all four listed zero-based indices.
This does not establish numerical equivalence, excuse lost answers or
qualify performance. No external engine was retimed in this run.

## One deployment through the Rust SDK and shared service

With MuxRT bc68ffb4 and AxonMill 6856004 on RTX 5060 Ti, the [paired
artifacts](shared-pair.json) use an SDK turn limit of 16, three service
slots and a maximum batch width of two. The [session replay](shared.json)
compares each isolated service response with a Rust stream_input process
that handles all four split requests. Both imports matched uncached source
recomputation on all 72 generated IDs. Each service then held three sessions,
cancelled one, reused its slot, resumed the active sessions concurrently
and reported no remaining session owners. Each import recorded 48 of 51
per-request decode steps at width two. Scheduling can vary on another run.

To replay, first export the branch as above. From MuxRT use the matching
host, graph builder and optimizer, with SDK set to the release build of
`cargo build --locked --release -p muxrt --example stream_input`. AXONMILL
is the source checkout and D is this evidence directory.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$ROOT/branch/exports/decoder.onnx" \
  --peer-graph "$ROOT/branch/exports/decoder.pt2" --prefill-rows 16 \
  --max-sessions 3 --batch-size 2 --stream-turns 16 --output "$ROOT/shared"
python3 -Bm replays.benchmarks.graph_sessions "$HOST" "$ROOT/shared/onnx" \
  "$ROOT/shared/pt2" --sdk "$SDK" > "$ROOT/shared.json"
PYTHONPATH="$AXONMILL" python3 -B "$D/check_shared.py" "$ROOT/shared.json" "$ROOT/shared/pair.json"
```

For the archived result use the two JSON files in D with the last command.
