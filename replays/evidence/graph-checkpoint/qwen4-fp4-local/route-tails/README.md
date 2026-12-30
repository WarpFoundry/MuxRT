# Sharing reads across partially filled expert groups

The native scheduler can now reuse a resident expert's weight reads for
two or three adjacent jobs within the same wave. It previously submitted
each of those jobs separately. A full group still has four jobs, and a
singleton uses the original path. This does not change the number of wave
launches, victim selection, rank order or workspace capacity.

## MuxRT against itself

RTX 5060 Ti, original nine shards, [A16 plan](../routed-batches/a16.json).
The control d248340b matches the [previous worker](../prefill-grid/).
The candidate is a0aa795f. Each service process ran five rounds with two
warmups per length per round. Cells are median TTFT in milliseconds and
decode throughput in tokens/s. Rows are in process order.

| Run | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 139.62 / 40.65 | 469.13 / 53.70 | 1491.02 / 51.99 |
| tail1 | 140.78 / 59.01 | 421.14 / 59.47 | 1333.47 / 56.37 |
| tail2 | 122.05 / 56.47 | 420.73 / 61.16 | 1325.86 / 56.97 |
| base2 | 268.54 / 50.19 | 550.25 / 51.07 | 1621.59 / 48.35 |

The controls varied considerably. The first short comparison regressed
by 1.16 ms. Do not attribute the full service difference to the change.
Single-token decode selects distinct experts and cannot exploit this reuse.

One separate CUPTI capture per worker shows the following summed routed
projection time. Both captures used the same measured prompts. These
times exclude other kernels, copies, waiting and client transport.

| Prompt | Launches per worker | Control (ms) | Candidate (ms) |
|---:|---:|---:|---:|
| 16 | 626 | 36.455 | 28.940 |
| 128 | 1,250 | 165.003 | 143.824 |
| 512 | 4,994 | 555.877 | 526.043 |

Run the [native expert test](../../../../../extensions/mixed-moe/check-experts.sh)
with the checkpoint and layout. It compares groups of 4+1, 3+2 and 2+3
against independent jobs with both activation policies. It also verifies
scattered outputs, unaligned inputs and untouched slots in short waves.
For service reproduction follow the [launch procedure](../lookup-tiles/#reproduction)
and use [waves.sh](../exact-products/waves.sh) on the worker trace.

Run `bash check.sh` here to check the trace totals, regenerate service
summaries and verify the token IDs and log probabilities of all 180
requests against the frozen control. The candidate matched all scored
resume samples and 768 archived answers (245/384 and 248/384). Source
hashes passed before and after evaluation. This establishes regression
coverage within MuxRT only.

## Independent GB206 comparison

**All three lengths missed the target.** The original shards passed
verification before and after the runs. The local Flare 0.7.8 development
core is the [same export](../gb206-replay/#independent-preparation).
Its 30,720 unit input scales remain unresolved. These are diagnostic
results. The [two Flare answer passes](../gb206-replay/report.json) were
not rerun. MuxRT reproduced its previous answers, so it still misses
20 answers that were correct in both of those passes.

Each cell lists MuxRT followed by Flare. Device prefill comes from five
separate alternating rounds with CUPTI. TTFT and decode come from five
alternating rounds without tracing. Each turn starts a fresh process,
warms each length twice, then measures one sample per length. The two
sets of medians are independent and cannot be subtracted to obtain
transport overhead. Decode uses 15 inter-token intervals. Generated IDs
differed on 10 of 15 untraced measured pairs, which can affect decode.

| Input | Device prefill (ms) | Client TTFT (ms) | Decode (tokens/s) |
|---:|---:|---:|---:|
| 16 | 182.31 / 106.25 | 183.22 / 83.16 | 54.61 / 77.39 |
| 128 | 483.86 / 153.01 | 498.11 / 171.45 | 52.68 / 80.82 |
| 512 | 1705.60 / 277.12 | 1387.84 / 278.58 | 55.62 / 78.98 |

At 512 tokens the device recorded 11,542 / 2,413 kernels, 1,160 / 249 ms
of activity and 552 / 28 ms between activities. Host-to-device copies
took a summed 62 / 96 ms. Copies can overlap kernels. Reducing transfers
alone cannot close this gap. GPU activity includes waiting kernels.
Peak sampled process VRAM was 14,276 / 15,474 MiB in the untraced runs.
The host placements and API transports differ as in the previous replay.

Use the [same launch commands](../gb206-replay/#reproduction) with the
candidate worker and [these binaries](binaries.sha256). From this directory
run `bash ../gb206-replay/check-speed.sh /path/to/q4-speed .` to recompute
the [client](pairs/report.json) and [device](device/prefill.json) reports
and verify the resource summaries. The compressed device slices cover the
first measured start through the last measured arrival in each turn.
They reproduce the report from the full traces. The local `check.sh`
also compares MuxRT token IDs and scores in both series with tail1.
