# Capturing one 15-token continuation

MuxRT 854a66f4, AxonMill f545ff2, RTX 5060 Ti, sm_120, CUDA 13.
Rebuilt the [direct history plans](../direct-history-suite/) and checked
the same manifests, weights, stream settings, input and native output IDs.
The first token is delivered before the probe starts. CUDA events bracket
the next 15 steps from the first feedback embedding through the last
argmax. There are 4590 captured nodes for SmolLM2 and 4290 for Qwen3.

One request keeps the same prefill and allocations while the private
worker launches the graph four times, overwriting the same continuation
slots. Only the final IDs are observed. Neither executable nor pointers
escape the request. Direct and capture ran in opposite orders on the two
frontends. Each arm discarded six prompts and retained eight per length.
Warm time is the median of the last three launches per request, then the
median over both imports. The capture arm's client time includes graph
construction and four launches. It cannot represent production latency.

| Checkpoint | Prompt | Direct ms | First launch ms | Warm ms | Historical target ms | Further time reduction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | 16 | 21.053 | 20.667 | 20.331 | 18.166 | 10.7% |
| SmolLM2 | 128 | 21.449 | 21.008 | 20.737 | 19.315 | 6.9% |
| SmolLM2 | 512 | 23.198 | 22.778 | 22.473 | 19.581 | 12.9% |
| Qwen3 | 16 | 54.842 | 54.556 | 54.277 | 49.590 | 8.6% |
| Qwen3 | 128 | 55.435 | 55.044 | 54.744 | 51.177 | 6.5% |
| Qwen3 | 512 | 58.909 | 58.595 | 58.316 | 51.739 | 11.3% |

The historical target is the lowest peer client median across both engines
and launch orders. This is a planning estimate using earlier measurements.
Even ignoring input, completion, graph construction and address updates,
warm replay exceeds that budget. Keep direct execution. Prioritize reducing
the work submitted on the GPU across the graph. Neither peer was rerun.

## Replay

From MuxRT, run the CPU check with the archived inputs.

```sh
PYTHONPATH=. python3 -B replays/evidence/graph-checkpoint/decode-burst/recheck.py
```

For GPU reproduction use a disposable copy of the installed decoder builder
and the same checkpoint exports at capacity 640. Set PROBE to the builder's
worker path after removing its original worker in that private copy.
Use a new PAIR directory, HOST at the private installation and S set to
smol or qwen. The probe only supports this 15-step command. Never distribute it.

```bash
MUXRT_GRAPH_ARCH=sm_120 sh replays/benchmarks/graph_cuda/build-decode-burst.sh "$PROBE"
R=replays/evidence/graph-checkpoint/direct-history-suite/$S
gzip -dc "$R/trials.json.gz" | jq .plans.combined_contiguous > "$PAIR/plan.json"
for fmt in onnx pt2; do
  "$HOST" import --graph "$EXPORTS/decoder.$fmt" "$PAIR/$fmt" --plan "$PAIR/plan.json" --batch-size 1
  jq -c '.direct_stream={"turns":16,"cpu_placement":"inherit"}' "$PAIR/$fmt/deploy.json" > "$PAIR/tmp"
  mv "$PAIR/tmp" "$PAIR/$fmt/deploy.json"
done
python3 -Bm replays.benchmarks.graph_decode_burst "$HOST" "$PAIR" "$CHECKPOINT" \
  "$R/weight-audit.json" "$R/vllm-perf.json.gz" "$PROBE"
```
