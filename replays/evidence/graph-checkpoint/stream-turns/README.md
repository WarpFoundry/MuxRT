# Direct stream turns on one RTX 5060 Ti

The [previous procedure](../dual-reference/README.md) applies with AxonMill
b58491a. Append `--turns 16` to both graph_baseline and graph_quality
for each external comparison. For the independent screens, use the native
deployment and matching audit from each frontend with graph_baseline,
`--capacity 640 --screen-turns 16` and no reference or capture flags.

The worker may advance up to 16 independent steps per host round trip,
stopping at the first client event. This does not change the scheduler.
The [boundary replay](boundaries.json) contains the input lines and common
responses from direct streams run with reuse at limits 1 and 16. Both stopped
at 7 and 20 tokens, finished at 24 and handled a second 18-token request.

## Within-deployment comparison

Each cell gives the median milliseconds for 15 tokens after the first,
in run order (limits 1, 16, 16, 1). All runs returned identical token IDs
within each screen and peaked at 1634 MiB. First-token timings did not
establish a consistent improvement. The default remains one step.

| Source | Prompt 16 | Prompt 128 | Prompt 512 |
| --- | --- | --- | --- |
| [ONNX](onnx-screen.json.gz) | 59.51 / 57.35 / 57.52 / 59.62 | 59.85 / 58.05 / 58.07 / 60.06 | 63.89 / 61.70 / 61.67 / 63.75 |
| [Torch](pt2-screen.json.gz) | 59.64 / 57.49 / 57.41 / 59.56 | 60.43 / 58.01 / 58.01 / 60.71 | 63.44 / 61.79 / 61.61 / 63.96 |

## External comparisons

The [decision](decision.json) reports reference latency divided by MuxRT
latency. Values below one favor the reference. Qualification also checks
both orders independently.

| Reference | Prompt 16 first / decode | Prompt 128 | Prompt 512 |
| --- | --- | --- | --- |
| [vLLM](vllm-perf.json.gz) | 1.657 / 0.911 | 1.099 / 0.905 | 0.900 / 0.886 |
| [SGLang](sglang-perf.json.gz) | 1.318 / 0.863 | 0.943 / 0.882 | 0.833 / 0.842 |

On the frozen 384 questions both native frontends scored 86 against
87 for [vLLM](vllm-answers.json.gz) and 87 for [SGLang](sglang-answers.json.gz).
[Promotion](promotion.json) exited with status 1 and produced no deployment.
These results describe one BF16 checkpoint and a single client.

To recompute, set WORK to an empty directory and AXONMILL to its checkout.
Run from the MuxRT root with Bash.

```bash
D="$PWD/replays/evidence/graph-checkpoint/stream-turns"
LABELS="$PWD/replays/evidence/agent-mix/channel/labels.json.gz"
for f in "$D"/*.json.gz; do gzip -dc "$f" > "$WORK/$(basename "$f" .gz)"; done
(
  cd "$AXONMILL"
  python3 -Bm axonmill.compilers.qualify_decoder "$LABELS" \
    "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
    --second "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/decision.json"
  python3 -Bm axonmill.compilers.build_optimizer "$WORK/optimizer"
)
cmp "$WORK/decision.json" "$D/decision.json"
status=0
"$WORK/optimizer" promote-decoder-v2 --labels "$LABELS" --candidate paired \
  "$WORK/vllm-answers.json" "$WORK/vllm-perf.json" \
  "$WORK/sglang-answers.json" "$WORK/sglang-perf.json" > "$WORK/promotion.json" || status=$?
test "$status" = 1
cmp "$WORK/promotion.json" "$D/promotion.json"
```
