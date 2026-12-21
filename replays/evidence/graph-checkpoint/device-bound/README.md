# Binding external qualification to a physical CUDA device

Reproduce the [combined BF16 experiment](../plan-competition/README.md#external-qualification-at-capacity-640)
with AxonMill d466549, the release host and the installed graph builder
from the packaging script. The Qwen3-0.6B checkpoint is unpruned, with
BF16 weights and KV, no speculation, greedy decoding, one active request,
640 token capacity, 512 prefill rows and 16 stream turns. Both imports
match all 311 audited parameters. Their workers, manifests, weights and
audit reports compared byte for byte before measurement.

The capture records the CUDA queue digest and the full device label.
A device probe and NVML must agree on the GPU. The evidence also keeps
two distinct digests. The checkpoint audit hashes the graph definition.
The physical plan hash follows the installed selector and excludes batch
admission fields, which are checked separately. The full manifest digest
still covers those fields. The capture checks the deployment and environment
again before emitting the report. Evidence is local and trusted.

## Contract tests

The positive publication check used synthetic evidence and placeholder
files in a temporary directory. It exercised the standalone optimizer
and installed selector without executing the placeholder worker.
The selector accepted the matching directory and rejected separate
changes to the worker, weights, manifest and available session budget.
Tests also change the GPU identifier with its model name held constant.
These checks establish compatibility only. The actual benchmark below
determines eligibility.

## Real benchmark

Both imports scored 86/384. Each peer scored 87/384. The following
ratios divide reference latency by MuxRT latency, pooling launch orders.

| Engine | Prompt tokens | First token | Decode |
| --- | ---: | ---: | ---: |
| vLLM | 16 | 1.671 | 0.929 |
| vLLM | 128 | 1.126 | 0.922 |
| vLLM | 512 | 0.922 | 0.904 |
| SGLang | 16 | 1.428 | 0.887 |
| SGLang | 128 | 1.023 | 0.903 |
| SGLang | 512 | 0.870 | 0.857 |

The release check includes each launch order. The lowest ratios across
orders were 0.849 first and 0.854 decode. The standalone optimizer
returned 1 with no selected candidate and no release directory.

## Replay

From the MuxRT root set AXONMILL to the absolute optimizer checkout and
WORK to an empty absolute directory. The script verifies both decisions.

```sh
set -e
D="$PWD/replays/evidence/graph-checkpoint/device-bound"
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
