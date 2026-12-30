# Page-locked expert storage on RTX 5060 Ti

**Leave pinning off by default.** Locking pages can avoid driver staging
on a cache restore. The service results varied by run, including a slower
first enabled run. No samples were dropped. Neither series qualifies as
a comparison with Flare.

## One binary, two plans

MuxRT b198458a ran [the original plan](../routed-batches/a16.json)
and [an opt-in plan](plan.json) produced by
[AxonMill 9052392](https://github.com/WarpFoundry/AxonMill/commit/9052392).
The latter adds only `allocation.pinned_expert_slots: 606`. Both use
6,677 GPU slots, 3,920 host slots, a 7,383 MiB host grant and a
14,848 MiB device grant. The package worker hashes match.

Each cell lists the median TTFT in milliseconds and decode throughput
in tokens/s over 15 intervals. Each fresh process ran five rounds with
two warmups per length per round and 16 generated tokens per request.
Rows follow launch order. The pooled medians below use all 20 measured
requests per input length per plan.

| Process | 16 | 128 | 512 |
|---|---:|---:|---:|
| off1 | 122.64 / 61.54 | 417.96 / 56.55 | 1316.98 / 59.66 |
| opt1 | 135.95 / 40.09 | 553.12 / 49.50 | 1730.55 / 51.31 |
| opt2 | 127.21 / 56.48 | 404.92 / 59.66 | 1312.15 / 57.72 |
| off2 | 124.04 / 53.94 | 429.33 / 56.46 | 1316.26 / 56.75 |
| opt3 | 123.05 / 61.55 | 399.29 / 61.98 | 1319.78 / 57.89 |
| off3 | 123.02 / 55.67 | 421.16 / 61.01 | 1330.13 / 56.61 |
| off4 | 124.70 / 57.47 | 442.87 / 60.09 | 1347.55 / 57.75 |
| opt4 | 131.99 / 58.53 | 401.84 / 57.01 | 1353.10 / 60.54 |
| **Off pooled** | 123.53 / 56.57 | 422.61 / 59.18 | 1327.30 / 57.05 |
| **Opt-in pooled** | 132.46 / 54.25 | 422.60 / 55.73 | 1372.04 / 57.53 |

[Matched deltas](paired.json) compare the same prompt and round within
each process pair. At 512 tokens 12 of 20 TTFTs and 10 of 20 decode
intervals improved. A median of differences can have the opposite sign
from a difference of medians. Concurrent host I/O was uncontrolled.

## Allocation and lifetime

The worker cache owns all immutable host images and the CUDA upload stream.
The first N host images can occupy page-locked blocks of up to 32 MiB.
Each block contains only whole slots. With N set to 606 the upper bound
is 1,022.625 MiB per worker within the existing grant. A failed allocation
leaves existing pages intact. Remaining images use ordinary host memory
until teardown. The stream is drained before any pages are freed.
The count is a ceiling. The actual service high-water mark was not
instrumented. Older plans omit the field and lock no expert pages.

The [native check](native.txt) deliberately failed the first and second
allocation in separate runs. It recovered 20 evicted gate matrices byte
for byte with 0, 18 and 20 pinned slots. It also replayed alternating
layers with seven pinned slots among sixteen host images. The original
shards passed their manifest checks. Each enabled worker reproduced all
five scored continuation samples and the same 768 answers (245 and 248
correct). The existing [Flare accuracy gap](../route-tails/) remains.

## Pilot and reproduction

The earlier pilot used 55ef7eda and a disposable build with
[pilot.patch.gz](pilot.patch.gz) applied to that revision. Both used
the original plan. The patch fixed a 1 GiB ceiling before plan support
was added. Run order was base1, pin1, pin2, base2, pin3, base3, base4,
pin4. Its [pooled enabled](pin-pooled.json) and [control](base-pooled.json)
medians favored pinning. This did not repeat consistently. Pilot CUPTI
captures were separate, one per worker, using the 4096-byte marker and
[gaps.sh](../route-overlap/gaps.sh). A gap next to an upload does not
establish why the GPU waited.

Use the AxonMill A16 recipe with `--pin-experts 606` for the opt-in plan.
Run `extensions/mixed-moe/build.sh PLUGINS PLAN`, then
`extensions/mixed-moe/check-plan.sh PLUGINS CHECKPOINT` for each plan.
Use the [service procedure](../lookup-tiles/#reproduction) with a 2048-token
context and one session. Run `bash check.sh` here to recompute all four
pooled reports and both paired reports and check the 720 service requests
against the original IDs and log probabilities, including warmups.
