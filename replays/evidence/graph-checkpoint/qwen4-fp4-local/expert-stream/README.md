# Overlap expert restores with routed computation

On one RTX 5060 Ti, moving restores from immutable host images to a
separate CUDA stream reduced median 512-token time to first token
(TTFT) by 6.3% and 6.6% in two process pairs. The benefit was smaller
at 16 tokens. Decode results were mixed at 128 tokens. The remaining
[Flare comparison](../local-greedy/) is open.

## Scheduling and ownership

The cache owns one lazy nonblocking upload stream and a reusable event.
The blocking router download completes the previous layer's work. After
that point, each dispatch acquires each selected expert at most once.
If the replaceable slot count covers the upper bound on acquisitions,
the LRU cannot evict a slot acquired earlier in this dispatch. A newly
fixed slot consumes at most one slot from the same budget. For smaller
caches, restores stay on the compute stream.

Each wave waits on the event only if new restores were queued. An
abandoned batch drains any outstanding unconsumed transfers. The cache
drains its stream before destroying device slots and host images. Original
shard reads continue to use the previous path because those staging
buffers can be reused. This change does not pin the host tier or allocate
additional expert slots. Pageable source transfers can still block the host.

## Service runs

Use the [service procedure](../lookup-tiles/#reproduction) with the
[A16 plan](../routed-batches/a16.json), control e0f5caf3 and these
[binaries](binaries.sha256). Each fresh process ran five rounds with
two warmups and one timed request per input length per round. Cells show
median client TTFT in ms and subsequent decode tokens/s over 15 intervals.
All 180 responses including warmups reproduced the archived greedy IDs
and log probabilities. The table follows launch order.

| Process | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 148.51 / 54.82 | 629.96 / 52.98 | 2153.08 / 44.01 |
| stream1 | 141.01 / 59.33 | 581.98 / 57.12 | 2017.06 / 48.20 |
| stream2 | 142.40 / 60.33 | 567.40 / 55.84 | 2013.21 / 49.42 |
| base2 | 147.70 / 57.68 | 617.48 / 57.48 | 2156.09 / 47.82 |

## GPU overlap

Separate [CUPTI captures](../../../../benchmarks/decoder_panel/q4-speed/)
ran base then stream between base1 and stream1, using the 4096-byte marker.
Run `bash overlap.sh DEVICE.json WORKER.tsv` during capture. Columns in the
archived TSV files are prompt length, phase, expert transfer count, count
overlapping any kernel, total transfer ns, overlap ns and memset ns.
The script intersects each 1,769,472-byte H2D transfer with the union of
kernel intervals. GPU IDs in client logs are anonymized.

| Prompt | Transfers in prefill | Overlapping, base → stream | Overlap ms, base → stream | Device idle ms, base → stream |
|---|---:|---:|---:|---:|
| 16 | 65 | 0 → 7 | 0 → 0.76 | 72.93 → 67.65 |
| 128 | 169 | 0 → 53 | 0 → 7.95 | 139.09 → 136.36 |
| 512 | 494 | 0 → 309 | 0 → 39.60 | 267.92 → 250.84 |

No expert transfer overlapped a kernel during the traced decode steps.
These captures establish overlap during prefill. They cannot account
for the full change in service latency.

## Checks

Run `bash check.sh` here to verify the archived service summaries and
reconcile prefill overlap with summed activity time minus device busy
time. From the repository root, run
`bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT`. The test
alternates two layers in an eight-slot cache, forces 16 restores and
compares both outputs bitwise. Small-cache and failed-read cases also run.

The [cross-build replay](../grant-order/#comparing-native-implementations)
used the control source tree, installed stream plan and generated requests
filtered to step 127. All 14,402,560 FP32 logits matched across builds
and split-versus-full recomputation for 29 prompts at two positions.

The [installed worker](https://github.com/WarpFoundry/MuxRT/commit/1897fd8c)
matched uninterrupted IDs and scores at 16, 128, 512, 513 and 1009 input
tokens. From the decoder panel directory, run
`check-resume.sh HOST DEPLOYMENT --scores` and
`questions/run-q4.sh HOST DEPLOYMENT PANEL` for each frozen panel.
All prompts matched the frozen input IDs before archiving answers.
The 768 generated IDs matched the control, with 245/384 correct on
development and 248/384 on holdout. The [22 common misses](../reference-repeat/)
remain. The source manifest passed before and after testing.
