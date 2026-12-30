# Keeping four expert assignments together at wave boundaries

The trial closes a 64-job prefill wave early if its last one to three
slots would split a complete group for one expert. Smaller waves and
single-token decode are unchanged. This increases launch count while
letting more assignments reuse a weight read. Keep the current scheduler.
Both short-input comparisons regressed and the 128-token results changed
direction. The two long-input gains differed considerably in size.

## Single GPU service

Each row is a fresh MuxRT process on the same RTX 5060 Ti with the
original Qwen4 FP4-Local shards, W4A16, FP8 KV and one session. Each cell
gives median TTFT in ms and decode tokens/s over 15 intervals. Five
rounds per process include two warmups per length per round.

| Execution order | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| base1 | 153.41 / 41.19 | 545.19 / 37.53 | 1947.02 / 50.84 |
| pack1 | 171.48 / 41.14 | 563.16 / 50.94 | 1661.54 / 51.50 |
| pack2 | 155.48 / 60.56 | 528.77 / 59.39 | 1610.68 / 56.19 |
| base2 | 146.55 / 59.40 | 537.13 / 58.94 | 1632.31 / 57.72 |

All 2,880 generated IDs and log probabilities matched the archived
control across 180 requests. The checkpoint manifest passed after all runs.
Decode varied even with unchanged code.
This internal scheduling trial provides no new Flare or quality comparison.

## GPU activity and reproduction

Build acbcdaa3 with the [A16 plan](../routed-batches/a16.json) and apply
the decompressed [patch](candidate.patch.gz) only to the pack checkout.
Use the [same service and trace procedure](../tile-policy/) with
the [listed binaries](binaries.sha256). Both retained traces precede
the four service runs. An initial capture with an older client was
discarded because its reader rejected the 4096-byte output marker.

| Prefill length | Projection launches base / pack | Projection sum ms base / pack | GPU span ms base / pack |
|---|---:|---:|---:|
| 16 | 626 / 626 | 36.411 / 36.411 | 146.75 / 149.94 |
| 128 | 1250 / 1328 | 164.588 / 160.424 | 555.13 / 546.90 |
| 512 | 4994 / 5082 | 553.276 / 542.838 | 1712.20 / 1721.51 |

Projection sums cover grouped_wave and project_wave. The full span
includes idle time. At 512 tokens idle time rose from 275.22 to
291.53 ms in these single captures. Run `bash check.sh` here to verify
the service summaries, trace outputs, kernel totals and native expert
regression result. GPU identifiers in the logs are anonymized.
