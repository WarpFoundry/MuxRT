# Single-output Qwen3-4B service activity

Each request ends at its first token. No later decode can overlap another
request's first delivery. The client window still includes admission,
input transfers, model execution, vocabulary selection and delivery.
The timing is for a complete burst, not an average per-request latency.

On one RTX 5060 Ti, MuxRT used the stock qk-norm descriptor with
projection-cache-36. vLLM 0.35.0 and MuxRT used the same original
unpruned weights, full reductions, BF16 KV and weights, greedy selection,
four 1024-token slots, no speculation and no prefix reuse. Resident
representations differ. This run did not enforce a common memory ceiling.

Each shape uses one warmup and two measured bursts. CUPTI runs used
MuxRT then vLLM. Untraced controls ran in reverse order. All 20 measured
first IDs agreed across engines in each comparison. The prefixes overlap
and have no accuracy labels. This is a diagnostic sample.

| Width × input | Plain MuxRT ms | Plain vLLM ms | Input rate change | Traced MuxRT ms | Kernel union ms | Before / between / after activity ms |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 128 | 26.598 | 30.173 | +13.44% | 26.659 | 25.422 | 0.761 / 0.159 / 0.317 |
| 1 × 512 | 81.519 | 88.719 | +8.83% | 80.685 | 79.632 | 0.611 / 0.127 / 0.313 |
| 4 × 128 | 82.881 | 86.585 | +4.47% | 82.670 | 81.015 | 0.951 / 0.144 / 0.558 |
| 4 × 512 | 322.424 | 335.345 | +4.01% | 321.836 | 318.675 | 1.073 / 1.590 / 0.494 |

At 4 × 512, eliminating every uncovered interval would save only
3.157 ms of the observed 321.836 ms if kernel and copy costs stayed
fixed. The leading CUTLASS GEMM symbol alone sums to 291.890 ms.
The [capacity measurements](../capacity/README.md) already show high
sustained rates for large projections. Investigate the amount of work
and shape selection before changing launch scheduling for long inputs.
Uncovered intervals can include client work, synchronization and tracing
overhead. They cannot be attributed to a particular host component here.

## Recheck

Use the [activity replay environment](../activity/README.md#replay).
For fresh captures add --first-only to each activity_trace.py invocation
and to the checker with --compact. To check these receipts directly run

```sh
T=replays/benchmarks/native_stock
python "$T/check_activity_trace.py" replays/evidence/agent-mix/bf16-matrix/first-only "$BF" --first-only
```
