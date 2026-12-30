# Queue shared projections before waiting for the router

This diagnostic keeps the production worker at 6d3ca958. The candidate
queues the shared branch on the same stream after an asynchronous copy
of the selected experts. The host waits for the copy event and can then
prepare the placement order. A single 18 KiB pinned buffer covers all
40 layers for a 512-row chunk. If pinning fails for lack of memory, the
trial falls back to synchronous transfers.

## Service results

Each process ran five rounds on the original nine shards with the
[same AxonMill plan](../routed-batches/a16.json). Every round used two
warmups per length and one timed request per length. Cells give median
TTFT in milliseconds and subsequent tokens/s over 15 intervals.

| Process in order | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| base1 | 172.91 / 55.19 | 694.04 / 53.08 | 2405.69 / 47.76 |
| async1 | 172.68 / 57.28 | 716.72 / 57.74 | 2407.03 / 47.58 |
| async2 | 182.77 / 49.35 | 793.55 / 51.78 | 2621.85 / 37.16 |
| base2 | 176.05 / 54.74 | 727.67 / 50.83 | 2407.46 / 46.62 |

All 2,880 generated IDs and scores matched the archived control including
warmups. At 128 tokens decode improved in both pairs, while TTFT increased
in both. The 512-token decode and TTFT regressed in both pairs. Keep
the existing default. These are internal comparisons only.

## GPU activity gaps

Each separate CUPTI process ran one round. The table gives total GPU idle
milliseconds between a route readback and the first shared activation.
The prefill spans contain 40 such transitions and the following 15 decode
steps contain 600. Each cell gives control followed by candidate.

| Input | Prefill | Decode |
|---|---:|---:|
| 16 | 0.356 → 0.157 | 6.085 → 3.124 |
| 128 | 0.351 → 0.216 | 6.493 → 3.101 |
| 512 | 0.547 → 0.161 | 9.203 → 3.111 |

By comparison, gaps immediately before 494 expert uploads during the
512-token prefill summed to 1,880 and 751 ms. Adjacency alone cannot
identify the cause. Scheduling, host memory pressure, checkpoint reads
and CUDA submission can all affect these gaps. Activity tracing can
also change service timing.

## Reproduction

Run `bash check.sh` here. For fresh measurements, follow the
[service procedure](../lookup-tiles/#reproduction) with the A16 plan
above. In a separate checkout of 6d3ca958, apply the candidate with
`gzip -dc async.patch.gz | git apply -` from the repository root using
the full path to the patch. Use [q4-speed](../../../../benchmarks/decoder_panel/q4-speed/)
for the device captures with 4096-byte output markers. Run
`bash gaps.sh DEVICE.json WORKER.tsv` on each raw capture before cleanup.
The six TSV columns are prompt length, phase, adjacent activity, count,
total gap ns and largest gap ns. For consecutive expert uploads the
gap counts once, before the second upload. The archived aggregates
allow checking prefill idle totals and transition counts. Raw client
records replace GPU UUIDs with GPU-0.
