# Prepare sparse inputs while running the first layer

The second layer consumes token-dependent sparse rows. A grant of eight or
more tokens can read them while the worker gathers embeddings and executes
the first layer. Each grant owns at most one future. Its task gets a copy
of the IDs and history and only reads immutable tables by file offset.
The caller collects the result before entering the second layer, propagates
read errors and commits the next history at the end of the grant. A deferred
task runs at that same join point. Single-token decode and short tails keep
the direct path. Embedding hints cover at most 32 selected rows per window.

## Service results on RTX 5060 Ti

Follow the [service procedure](../lookup-tiles/#reproduction) with the
[512-row plan](../placement-trials/broad-plan.json). The control was
rebuilt from cc54c378. Both installed manifests are identical and specify
a 2,048-token context with one session. [Rebuild hashes](rebuild.sha256)
distinguish the build manifest from the installed manifest containing
those two settings. Both candidate builds produced the measured executable.

Each row is a fresh service process. Columns show median first-token
latency in milliseconds and subsequent throughput in tokens per second.
Each of five rounds per process used two warmups and one timed request
per length. Additional profiling and functional checks ran separately.

| Run order | 16 | 128 | 512 |
|---|---:|---:|---:|
| input5 | 157.15 / 55.98 | 744.62 / 52.49 | 2364.97 / 43.59 |
| base5 | 174.04 / 51.44 | 807.73 / 48.44 | 2549.11 / 31.95 |
| baseRepeat | 187.02 / 46.96 | 812.85 / 52.59 | 2874.53 / 41.24 |
| inputRepeat | 167.88 / 48.50 | 761.11 / 52.33 | 2382.18 / 44.11 |

The 512-token median was 7.2% and 17.1% lower in the two comparisons.
Load and page cache vary across processes. Decode varied even with the
same binary. At 128 tokens the repeat was slightly slower for decode.
Peak sampled GPU usage was 14,274 MiB in each run. The resource summaries
record incomplete observations under missing. The Flare columns of the
reports are historical diagnostics with sampling and speculation enabled.

## Correctness and device work

Run ./check.sh to recompute the reports and compare all 2,880 generated
positions and scores, five scored continuations and a live interruption
followed by a fresh request. GPU UUIDs are normalized. Run
`bash extensions/mixed-moe/check-lookup.sh "$MODEL" "$LAYOUT"` for the
byte check on 8,192 sparse rows including discarded work and invalid
requests. The checkpoint passed the digest checks before and after timing.

The [candidate trace](device.json) and [control trace](base-device.json)
contain identical kernel counts and transfer byte totals at every length.
For 512 tokens, gaps preceding the 8 MiB embedding transfer and the 8 KiB
and 1 KiB sparse uploads together account for 96.27 ms in the candidate
and 197.51 ms in the control. The control trace overlapped a filesystem
search, so these gap durations are exploratory. Each gap is grouped by the
next operation. That label does not establish its cause. Use the
[trace procedure](../../../../benchmarks/decoder_panel/q4-speed/) with the
corresponding raw TSV and pass the generated device report as argument to
[activity.sh](../batched-prefill/activity.sh).

### Reversed trace order

A second pair ran after both panels with no concurrent file search.
[Control](recheck/base-device.json) ran before [candidate](recheck/device.json).
The same three upload sizes accounted for 299.28 and 93.19 ms of preceding
idle time at 512 tokens. Gaps before expert transfers moved the other way,
from 666.73 to 770.43 ms. The total device prefill span changed from 2,935
to 2,834 ms. At 128 tokens the span increased from 886 to 959 ms. Each is
a single instrumented observation, separate from the service medians above.

## Frozen panels

The installed binary used for the service runs also completed the two
[384-question panels](accuracy.json). Responses were identical to the
previous worker, with 246 correct on development and 247 on holdout.
The highest raw score in the Flare sampling probe was correct on 18 and
19 questions respectively that MuxRT still missed. Sampled GPU memory
peaked at 14,274 MiB in both processes. Resource summaries include counts
of incomplete observations. Original input digests matched after the
panels and again after the final trace.
