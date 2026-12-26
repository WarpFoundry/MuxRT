# Measured decisions for mixed prefill and decode · 26 December 2026

Two BF16 requests arrive in one JSON array on a GeForce RTX 5060 Ti 16 GiB
(595.112.07). One has 16 input tokens and the other 768. Both use a
128-token prefill cap, greedy sampling and ten output tokens. We use
the native full-window execution path with two sessions.

| Model | Policy | Mixed turns | Pair ms | Short request ms | Worst short decode gap ms | Long first token ms |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Separate | 0 | 65.37 | 50.85 | 7.71 | 39.04 |
| | Shared | 80 | 61.30 | 46.78 | 6.15 | 34.99 |
| | Adaptive | 80 | 61.34 | 46.81 | 6.15 | 35.02 |
| | Slice | 0 | 77.31 | 57.04 | 7.49 | 43.03 |
| Qwen3-4B | Separate | 0 | 395.09 | 309.08 | 43.48 | 244.47 |
| | Shared | 80 | 353.88 | 267.83 | 34.48 | 203.26 |
| | Adaptive | 80 | 353.99 | 268.02 | 34.49 | 203.41 |
| | Slice | 0 | 476.34 | 356.07 | 44.27 | 270.59 |

Mixed turns count shared dispatches involving both phases across 16
measured pairs per row. The other columns show medians across those pairs.
Pair time runs from earliest acceptance through last completion. Short
time and long first token use host trace times from the corresponding
acceptance. Gap is the longest interval between consecutive short-request
token completions in each pair. These times exclude client transport.

Separate uses different batch keys for the two phases. Shared opts both
requests into the existing mixed worker path. Adaptive adds the new
cost comparison. Slice adds a deliberately restrictive 1 ms interactive
batch target to adaptive. It limits other batches too and cannot interrupt
a running step. In these cases shared execution beat separate execution.
Adaptive retained the same grouping. No additional speedup from the new
comparison was established here. The slow-combination branch is covered
by controlled scheduler tests in [admission.rs](../../../../src/platform/crates/dispatch/tests/admission.rs).

[Hyperflare's phase-aware scheduling](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/scheduler/policy.rs#L2343-L2374)
motivated comparing the cost of compatible continuations. MuxRT uses only
recent direct timings for the proposed batch, its existing rows and the
new peer. It keeps the original decision if any estimate lacks evidence.
A rejection leaves the new peer available and consumes no slot or work
budget. See [deployment settings](../../../../docs/interfaces.md#预填充与解码混合调度).

## Reproduction

Use Bash and jq with a native release host built with scheduler and
decoder-chat features and the matching dense CUDA worker with cuBLAS.

```sh
for size in 0.6 4; do
  bash replays/benchmarks/decoder_panel/mixed-turns.sh "$HOST" ~/models/Qwen3-${size}B
done
```

Each mode starts a fresh process. Two isolated requests supply single-row
measurements, then one warmup pair precedes eight measured pairs. The
second pass reverses mode order. The script checks the ID sequences of all
20 responses per process against the first pass's separate run for the
same model. Both models passed. This synthetic workload makes no claim
about task accuracy or relative performance against an external engine.
[Raw host measurements](results.jsonl) use microseconds.
