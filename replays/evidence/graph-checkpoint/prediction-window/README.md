# Bounded validation of greedy token feedback

The graph worker now checks intermediate decode IDs together before
returning a direct stream command. A final result or generation boundary
also validates the returned IDs. A negative prediction stays in the history
and cannot index the embedding table. Invalid requests fail before the
worker returns any progress for that command. Ordinary single-step calls
remain synchronous. The request scheduler and public step API are unchanged.

## Isolate the worker from the host

Build a control worker from MuxRT fe3adba7 and a candidate from this
revision with the same compiler and CUDA flags. Use the same native-chat
host and sm_120 graph builder. Follow the [paired export procedure](../dual-reference/README.md)
through the two checkpoint audits. Create CONTROL as a copy of the ONNX
deployment replacing only package/worker with the trusted control worker.
From MuxRT, run both commands for each F in onnx and pt2, substituting
the absolute paths to the corresponding deployment and audit.

```sh
python3 -Bm replays.benchmarks.graph_baseline "$HOST" "$WORK/$F" "$CHECKPOINT" \
  "$WORK/$F-audit.json" --capacity 640 --screen-turns 16
python3 -Bm replays.benchmarks.graph_baseline "$HOST" "$WORK/$F" "$CHECKPOINT" \
  "$WORK/$F-audit.json" --capacity 640 --screen-worker "$CONTROL" --turns 16
```

[ONNX](onnx.json.gz) and [Torch](pt2.json.gz) first compare limits 1 and
16 on the candidate. This includes the earlier communication savings.
The separate [ONNX](onnx-vs.json.gz) and [Torch](pt2-vs.json.gz) runs keep
both workers at 16 in control, candidate, candidate, control order. The
[AxonMill comparison](comparison.json) reports control/candidate ratios.
Across 16, 128 and 512 prompt tokens, the lowest median decode ratio was
1.0001 for ONNX and 0.9954 for Torch. IDs were identical and all runs
peaked at 1634 MiB. This checkpoint shows no consistent gain from the
new validation strategy alone. The stream default stays at one.

## Independent protocol and error checks

```sh
python3 -Bm builders.graph.check_stream_window "$HOST" "$WORKER" \
  "$CONTROL/package/worker" "$AXONMILL/axonmill/compilers/prefix.py"
```

The [small BF16 replay](tiny.json) generates a deterministic sequence
using an embedding and projection with no attention. It checks partial
results at 14 and 33 tokens before finishing at 96, crossing multiple
pages. After at least 200 ms warmup per process, each process serves 128
requests. Median end-to-end times in launch order were 0.897 ms (new),
1.867 ms (old), 1.638 ms (old), 0.968 ms (new). This is a deliberately
small control for host overhead. Its speedup does not generalize to LLMs.
The new worker rejected all 20 nonfinite cases at limits 1 and 16 without
returning token IDs. Poisoned rows covered intermediate and terminal
positions, including both sides of a window boundary.

## External comparisons

Follow the [dual reference commands](../dual-reference/README.md) with
`--turns 16` on both graph_baseline and graph_quality. No pruning or
speculative decoding was used. The paired deployment and references used
the same Qwen3-0.6B source, BF16 and 640-token capacity on an RTX 5060 Ti.
The recorded first token is client-visible latency including prefill.
Decode covers the next 15 tokens after resuming. Values are pooled median
reference latency divided by MuxRT latency.

| Engine | 16 first / decode | 128 first / decode | 512 first / decode | Peak MiB |
| --- | --- | --- | --- | --- |
| [vLLM](vllm-perf.json.gz) | 1.334 / 0.909 | 0.926 / 0.903 | 0.822 / 0.884 | 1762 |
| [SGLang](sglang-perf.json.gz) | 1.350 / 0.864 | 0.938 / 0.886 | 0.833 / 0.841 | 2358 |

MuxRT peaked at 1634 MiB. The change does not close the gap for decode
or longer prompts. The release gate checks each process order as well.

Both frontends answered 86 of 384 correctly. [vLLM](vllm-answers.json.gz)
and [SGLang](sglang-answers.json.gz) each answered 87. The
[qualification](decision.json) failed and [promotion](promotion.json)
returned 1 without creating a release directory.

Recompute with AxonMill 9db4891 from the MuxRT root, setting AXONMILL to
its checkout and WORK to an absolute, empty temporary directory.

```sh
D="$PWD/replays/evidence/graph-checkpoint/prediction-window"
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
(cd "$AXONMILL" && python3 -Bm axonmill.compilers.compare_stream_workers \
  "$WORK/onnx-vs.json" "$WORK/pt2-vs.json" > "$WORK/comparison.json")
cmp "$D/comparison.json" "$WORK/comparison.json"
```
