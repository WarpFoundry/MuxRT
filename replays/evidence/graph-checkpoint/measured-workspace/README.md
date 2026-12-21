# Measure plans under a session memory budget

AxonMill 27138b8, MuxRT decoder builder and runtime on RTX 5060 Ti.
The main comparison holds execution choices fixed after selection. The
only changes to the plan are the explicit scratch assignment and the
row budget for full logit diagnostics.

## Reproduction

Use the two [prompt panels](../phase-providers/) and exported graphs
from a local BF16 checkpoint at capacity 640. Set BUDGET to 20 for
SmolLM2-135M-Instruct or 83 for Qwen3-0.6B. Start in the MuxRT checkout
with an empty WORK directory. Set P to the directory holding both exports.

```sh
PANELS="$PWD/replays/evidence/graph-checkpoint/phase-providers"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$P/decoder.onnx" \
  --peer-graph "$P/decoder.pt2" --prefill-rows 512 --stream-turns 16 \
  --max-session-mib "$BUDGET" --compact-diagnostics \
  --measure-plans "$PANELS/screen.json" "$PANELS/holdout.json" --output "$WORK/result"
C="$WORK/result/onnx"
"$HOST" import --graph "$P/decoder.onnx" "$WORK/base"
jq 'del(.diagnostic_rows,.scratch_slots)' "$C/prefix-plan.json" >"$WORK/control.json"
"$HOST" import --graph "$WORK/base" "$WORK/control" --plan "$WORK/control.json"
cp "$C/deploy.json" "$WORK/control/deploy.json"
A="$AXONMILL/axonmill/compilers/check_weights.py"
python3 "$A" "$CHECKPOINT" "$C" --peer "$WORK/result/pt2" > "$WORK/audit.json"
python3 "$A" "$CHECKPOINT" "$WORK/control" > "$WORK/control-audit.json"
python3 -Bm replays.benchmarks.graph_workspace "$HOST" "$CHECKPOINT" \
  "$WORK/control" "$WORK/control-audit.json" "$C" "$WORK/audit.json" \
  --capacity 640 --packed --trace-length 19 > "$WORK/stream.json"
```

stats.json records uncompressed and packed inspection bounds for each
candidate before timing. The paired trials use seven samples per case
and a separate holdout. To reproduce a saved decision set D to the
smol or qwen directory here.

```sh
"$OPTIMIZER" select-graph-v1 "$D/run-0.json.gz" --repeat "$D/run-1.json.gz" \
  --max-session-mib "$BUDGET" --min-speedup 1 --verify-policy "$D/policy.json"
```

## Results on RTX 5060 Ti

Both selections retained combined and a normal prefill limit of 512 rows.
The control uses the same selected plan with diagnostic and scratch limits removed.

| Checkpoint | Budget (MiB) | Reserved per session (MiB, rounded up) | Process GPU peak (MiB) | Diagnostic rows |
| --- | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 20 | 65 → 18 | 578 → 546 | 512 → 12 |
| Qwen3-0.6B | 83 | 225 → 79 | 1634 → 1474 | 512 → 6 |

Both ABBA passes reproduced the peak readings. All 16 greedy IDs matched
for 16, 128 and 512 input tokens. A separate full vocabulary trace matched
at all 20 positions including one feedback token.

Control median time divided by compact median time, in input length order,
pooling the two launches per configuration (six warmups and 24 timed cases per launch).

| Checkpoint | First token | Remaining 15 tokens |
| --- | --- | --- |
| SmolLM2 | 0.976 / 0.987 / 1.002 | 0.997 / 1.002 / 1.001 |
| Qwen3 | 0.994 / 0.985 / 0.999 | 0.999 / 1.001 / 1.002 |

Keep compaction opt-in for memory-constrained deployments. First-token
latency increased by up to about 2.5% on short prompts. These paired runs
establish no consistent speedup or external engine parity.
