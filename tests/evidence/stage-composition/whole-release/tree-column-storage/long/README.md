# KV column compaction on the long tree panel

The FP8 Qwen3-8B release used the original long-panel draft selector and tree layout. The matched control retained per-layer KV copies. Each service replayed 64 requests after four warmups with batch one, worker CPUs 0–7, a 256-token cap, the same two explicit stop IDs and a fixed 15,360 MiB grant. Every generated sequence matched the frozen output. The draft, target and arithmetic were held constant. The changed operation copies already-verified KV columns after acceptance.

| Implementation | Decode tok/s | Request tok/s |
|---|---:|---:|
| Original array of per-layer copies | 106.988 | 95.058 |
| Single column kernel with first-use compilation | 107.201 | 95.222 |
| Prewarmed position-independent kernel | 107.210 | 95.233 |
| Prewarmed position-independent kernel, repeated start | 107.200 | 95.224 |
| Shipped package option | 107.210 | 95.234 |

The shipped package improved both measures over the original control and the previous suite's historical highs. The per-layer control was also used by the separate final-position experiment. The selected short and long packages use one common operator with different target graph layouts.

[Per-start rates and receipts](rates.json) · [Short panel](../short/README.md) · [Concurrent session checks](../sessions.md)

A separate foreground test cancelled a 256-token generation and immediately submitted the same eight-token foreground input. Each arm used two service starts and 16 cancellations in total. Grants and all foreground tokens matched. The control and shipped next-response P95s were 222.44 and 222.95 ms; next-dispatch P95s were 62.97 and 63.47 ms. Throughput improved in the long panel, while the foreground tail in this small sample increased by 0.51 ms. Across both throughput panels, verification rounds, proposed tokens and accepted tokens matched the original package for all 106 individual requests. [Cancellation statistics](../cancellation-summary.json) · [Service traces](../cancellation.json.gz) · [Matched verification counters](../counters.json)
