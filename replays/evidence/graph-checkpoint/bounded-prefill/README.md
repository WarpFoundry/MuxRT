# Bounded BF16 prefill storage

Single CUDA 13 session on RTX 5060 Ti, capacity 640 and 16 direct turns.
MuxRT decoder-preview-eb185542 with the standalone optimizer built from
AxonMill 221b6dc. The [strategy](strategy.json) budgets 80 MiB of
additional BF16 layouts independently of 128 MiB for session memory.

## External qualification on the selected deployments

2026-12-22. First ID passed 9 of 12 comparisons, up from 8 in the
[previous suite](../composed-suite/). Decode passed 2 of 12. Neither
checkpoint qualified. All four measured memory comparisons passed.

Ratios are peer latency divided by MuxRT latency at 16, 128 and 512
input tokens. Each order must also pass. Lost counts questions answered
correctly by the peer and missed by MuxRT. ONNX and Torch Export agreed
on all 384 answers per checkpoint. The timing path used ONNX.

| Workload | Peer | First ID | Next 15 | Correct MuxRT / peer | Lost | Peak MiB MuxRT / peer |
|---|---|---|---|---:|---:|---|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 2.463 / 2.196 / 1.095 | 1.084 / 1.059 / 0.989 | 44 / 43 | 0 | 494 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 2.534 / 2.168 / 1.266 | 0.953 / 0.994 / 0.924 | 44 / 44 | 1 | 494 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 1.684 / 1.100 / 0.911 | 0.972 / 0.965 / 0.943 | 86 / 87 | 2 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 1.426 / 0.980 / 0.869 | 0.924 / 0.946 / 0.899 | 86 / 87 | 1 | 1474 / 2358 |

Recheck from the MuxRT root. Exit 1 is the recorded negative decision.

```sh
D=replays/evidence/graph-checkpoint/bounded-prefill
rc=0
"$OPTIMIZER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen" \
  > replay.json || rc=$?
test "$rc" = 1 && cmp replay.json "$D/suite.json"
```

For a fresh external run use graph_suite as in docs/graph-runtime.md
with --strategy-file "$D/strategy.json" --event-trials --decode-first
--protect-from "$D/../composed-suite". This run used --pairs with the
measured deployments, both original export digests verified and fresh
dual-import weight audits. Times and plan choices can vary.

## Fixed comparison

Reuse the [previous trial](../replay-events/) and its dispatch choices.
Change only the provider bindings. The smaller workload fits unchanged.
On Qwen3 the planner keeps 32 private matrices and stages the other 52
using one buffer at 128 rows and above. Smaller prompts use native
weights for those 52 matrices. Extra weight storage fell from 336 to
78 MiB. Worker peak fell from the previous 1710 MiB to 1454 MiB.
The native baseline still has the smaller resident reservation.

Client medians in milliseconds across 16 requests per length, eight per
import. ONNX ran native then bounded. Torch Export reversed the order.

| Model | Plan | First ID at 16 / 128 / 512 | Next 15 at 16 / 128 / 512 | Peak MiB | Resident MiB |
|---|---|---|---|---:|---:|
| SmolLM2 | Native | 2.233 / 2.531 / 6.887 | 19.951 / 20.275 / 22.094 | 546 | 705 |
| SmolLM2 | Bounded | 2.053 / 2.327 / 5.734 | 18.963 / 19.318 / 21.101 | 494 | 781 |
| Qwen3 | Native | 4.551 / 7.410 / 18.565 | 53.766 / 54.346 / 57.786 | 1474 | 1586 |
| Qwen3 | Bounded | 4.490 / 6.466 / 17.823 | 53.677 / 54.218 / 57.856 | 1454 | 1664 |

Both imports reproduced the archived native IDs on all 384 questions
per checkpoint. All timed sequences matched. The 272 and 311 parameter
audits passed. The prior external quality gaps remain. The separate external run below uses the selected plans.

## Automatic selection

The optimizer remeasured the protected combined_graph plan alongside
the generated alternatives. SmolLM2 selected
calibrated_combined_graph_reserved_bounded_prefill out of ten plans.
Its manifest matches the fixed trial. Qwen3 retained combined_graph
out of six plans. The reserved bounded alternative missed at least one
paired decode comparison at every holdout length. The fixed timing
table above describes the candidate even where it was rejected.

To replay both decisions and the fixed timing and answer checks, run

```sh
D=replays/evidence/graph-checkpoint/bounded-prefill
PYTHONPATH=. python3 -B "$D/recheck.py" "$OPTIMIZER"
```

For fresh measurements use the previous replay-events procedure with
the same independent capacity 640 exports. For each checkpoint run

```sh
prior="$D/../replay-events/$NAME/policy.json"
"$OPTIMIZER" decoder-v1 --muxrt "$HOST" --graph "$EXPORTS/decoder.onnx" \
  --peer-graph "$EXPORTS/decoder.pt2" --auto-tune --max-session-mib 128 \
  --strategy-file "$D/strategy.json" --event-trials --decode-first \
  --protect-graph "$(jq -er .artifact.graph_sha256 "$prior")" --output "$PAIR"
```

For the fixed comparison import body.json.gz after decompression.
Use phase-layouts/replay.py with native and body and phase-layouts/quality.py
with the composed-suite references. Weight audits apply to both imports.
