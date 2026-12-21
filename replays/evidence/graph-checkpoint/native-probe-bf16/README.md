# BF16 paired deployment with native device monitoring

MuxRT 455bd7d1 on one RTX 5060 Ti. The installation includes the decoder
runtime, CUDA probe and graph builder. AxonMill 86ac8aa produced the
deployment. The portable verifier from ec3e5c7 independently reproduced
the two source audits with one command. It adds no inference code.

Use the [frozen settings and reference environments](../dual-reference/).
Use the same original Qwen3-0.6B BF16 checkpoint for all engines, greedy
sampling, 640 tokens, one live request, no pruning, speculative decoding
or prefix reuse. Exports and raw weights stay in the temporary build
directory. Use absolute paths, including a new WORK directory.

```bash
set -eu
"$BUILDER" decoder-v1 --muxrt "$HOST" --checkpoint "$CHECKPOINT" \
  --capacity 640 --keep-exports --stream-turns 16 --output "$WORK/pair" \
  --prefill-rows 512 --pair-projections --fuse-rms-rotary --parallel-linear \
  --fuse-residual-rms --max-session-mib 512
P="$WORK/pair"
"$OPTIMIZER" audit-decoder-v1 "$CHECKPOINT" "$P/onnx" --peer "$P/pt2" > "$WORK/audit.json"
python3 -m replays.benchmarks.graph_release "$HOST" "$BUILDER" \
  "$P/exports/decoder.onnx" "$P/exports/decoder.pt2" --pair "$P" \
  --prompt $(seq 1 17) --count 17 > "$WORK/probe.json"
"$BUILDER" verify-decoder-v1 "$WORK/probe.json" --require-pair --require-prefix-replay
```

Run the [quality and timing commands](../dual-reference/#reproduce-the-captures)
once per engine. Use the two deployments in `$P`, both graph paths in
`$P/exports` and `$WORK/audit.json` for both audit arguments. The original
capture used two separate byte-identical audit files. Time the ONNX
deployment. The two frontends have byte-identical manifests, workers and
weight payloads. Both run the full 384 questions in both orders.

The independent SmolLM2-135M-Instruct check used ec3e5c7 with capacity 128,
16 prefill rows, 16 stream turns and `--text --audit-weights`. Rechecking
in reverse frontend order reproduced [the audit](smol-audit.json). Flipping
one byte in the temporary peer weights and refreshing its mapping digest
failed against the checkpoint. No report was emitted for the altered pair.
This second workload checks the build contract only.

## Decision

AxonMill rejected publication and created no release directory. The
[decision](decision.json) contains the individual order checks. Both
imports scored 86/384. Each peer scored 87/384. Neither the native nor
the reference answers changed from the [previous paired comparison](../paired-stream/).
The audit verifies source parameters, excluding numerical equivalence of
generated rotary tables and intermediate activations.

The table shows pooled reference latency divided by MuxRT latency.
First token includes dispatch and delivery. Decode covers the next
15 tokens. Each engine must pass both orders at every length.

| Reference | Input tokens | First token | Decode |
| --- | ---: | ---: | ---: |
| vLLM 0.35.0 | 16 | 1.682 | 0.936 |
| vLLM 0.35.0 | 128 | 1.110 | 0.928 |
| vLLM 0.35.0 | 512 | 0.924 | 0.905 |
| SGLang 1.0.0 | 16 | 1.459 | 0.891 |
| SGLang 1.0.0 | 128 | 0.986 | 0.909 |
| SGLang 1.0.0 | 512 | 0.862 | 0.864 |

Peak process-group memory sampled during timing reached 1634 MiB
for MuxRT, 1762 MiB for vLLM and 2358 MiB for SGLang. The 10 ms poll
can miss transient peaks. Neither this workload nor the parameter
audit qualifies another architecture.

Replay the decision offline from MuxRT with the updated optimizer.

```bash
set -eu
D="$PWD/replays/evidence/graph-checkpoint/native-probe-bf16"
result=$(mktemp)
trap 'rm -f "$result"' EXIT
rc=0
"$OPTIMIZER" promote-decoder-v2 --details \
  --labels replays/evidence/agent-mix/channel/labels.json.gz \
  --candidate paired "$D"/{vllm,sglang}-{answers,perf}.json.gz > "$result" || rc=$?
test "$rc" = 1
cmp "$D/decision.json" "$result"
```
