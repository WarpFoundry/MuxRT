# Grouped prefill handoff on RTX 5060 Ti 16 GB

This is an internal scheduling comparison at f98fcfe0. Both arms use
the same host, worker, device, resolved catalog and greedy requests
without pruning or speculative decoding. The only switch is
`MUXRT_COOPERATIVE_YIELD`. The Qwen3-4B BF16 worker has 18 cached gate
layers and reserves 9,997 MiB. The NVFP4 worker reserves 4,462 MiB.
The two precisions serve different jobs in both arms. Their token
outputs are checked against their own isolated pairs.

Four fresh services ran in off/on/on/off order. Each ran four isolated
warmup pairs per model, then 50 bursts. A burst starts two priority 0
BF16 prompts, sleeps 35 ms and sends two priority 4 NVFP4 prompts
(33 and 49 tokens). The background lengths rotate through (768,768),
(512,768), (768,960), (959,513). Each job emits eight tokens.

The table uses the slower row of each pair, measured from host acceptance
to first dispatch, first token computation or final step completion.
Percentiles use nearest rank across 100 bursts per arm. Client throughput
counts all 32 generated tokens per burst over total timed wall duration,
including the stagger. This synthetic test does not measure task accuracy
or establish a speedup over an external engine.

| Metric in ms | Off P50 | Off P95 | Off P99 | On P50 | On P95 | On P99 |
|---|---:|---:|---:|---:|---:|---:|
| Foreground wait | 201.012 | 240.174 | 240.274 | 22.319 | 31.843 | 34.495 |
| Foreground first token | 210.836 | 250.087 | 250.676 | 32.554 | 42.244 | 44.535 |
| Foreground finish | 274.305 | 308.576 | 309.060 | 90.088 | 99.623 | 103.019 |
| Background finish | 452.260 | 485.799 | 486.658 | 451.658 | 492.795 | 495.396 |

All 800 measured outputs matched. In every enabled burst both background
rows paused in their first turn and resumed together after both foreground
requests finished. Foreground completion P99 fell 66.7%. Background P99
rose 1.8% and aggregate generation fell from 71.060 to 70.249 tokens/s
(1.14%). The hint remains opt-in.

## Reproduction

Use a CUDA build with cuBLAS support and the two local checkpoint
directories. Run in a fresh directory with absolute paths for the
binary and benchmark directory.

```sh
"$MUXRT" import "$BF" model
"$MUXRT" import "$FP" fp4
echo '{"models":[{"path":"model/package","device":"gpu","prewarm":false},{"path":"fp4/package","device":"gpu","prewarm":false}]}' > mixed.json
"$MUXRT" resolve mixed.json > catalog.json
python3 "$BENCH/grouped_handoff.py" "$MUXRT" catalog.json samples.jsonl
python3 "$BENCH/check_grouped_handoff.py" samples.jsonl
```

The [checker](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_grouped_handoff.py)
also accepts the archived `samples.jsonl.gz`. Rows store acceptance time,
output IDs and a trace of phase, dispatch, finish, width, hint publication
and work count. All timestamps are in microseconds within each service.
