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
