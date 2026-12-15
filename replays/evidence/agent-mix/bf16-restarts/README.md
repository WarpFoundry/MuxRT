# Qwen3-4B BF16 process restart check

Four fresh benchmark processes took exclusive turns on the same RTX 5060 Ti.
The first comparison ran MuxRT before vLLM. The second reversed the order.
Each launch warmed up on one pair and ran three trials of eight pairs.
The CLI, worker, weights, GPU and sampling settings match the earlier
[grouped run](../grouped-phases/README.md). The checker compares every
64-token continuation to its archived vLLM response. All matched.

| Launch order | MuxRT prefill | vLLM prefill | Change | MuxRT decode | vLLM decode | Change |
|---|---:|---:|---:|---:|---:|---:|
| MuxRT first | 5478.28 | 5413.73 | +1.19% | 96.61 | 96.41 | +0.21% |
| vLLM first | 5469.82 | 5406.94 | +1.16% | 96.70 | 96.39 | +0.33% |

Rates are median tokens per second within each launch. The small positive
decode difference persisted in both orders. Two comparisons on one GPU
do not establish a reliable lower bound. The benchmark excludes startup
time. The recorded PIDs and monotonic timestamps describe the parent
benchmark processes, each of which launches a fresh engine and waits
for its shutdown.

Use the rc33 executable and matching unstripped CUDA worker from the
grouped run, the Python interpreter containing vLLM 0.35.0 and the same
BF16 checkpoint. The output directory must be new. The replay checks
the archived worker hash, which can change with compiler debug metadata.

```bash
T=replays/benchmarks/native_stock
python "$T/restart_bench.py" "$BIN" "$VLLM" "$MODEL" "$OUT"
python "$T/check_restarts.py" replays/evidence/agent-mix/bf16-restarts --require-gains
```
