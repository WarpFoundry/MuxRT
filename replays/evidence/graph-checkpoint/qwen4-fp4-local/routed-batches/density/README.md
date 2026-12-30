# Density-based W4A16 dispatch

The worker can submit 64 expert assignments per wave when the mean
number of assignments per expert reaches the four-row reuse width and
the existing buffers fit. At top-8 with 256 experts this happens at
128 input rows. Smaller grants, single-row decode and A4 retain the
16-assignment limit. Slot replacement can end a wave earlier. There is
no change to eviction, per-token ranking, accumulation or model data.

For hidden width 2048 and intermediate width 512, the dormant activation
buffer holds 65,536 floats. This is exactly enough for two FP32
projections of 64 rows. The previous projection buffer holds the
32,768 BF16 intermediate values. Consumers and subsequent reuse are
ordered on the same stream. The [native check](native.json) exercises
full and partial waves, scattered writes, undersized scratch, and
127/128/129 rows under both two-slot and 64-slot caches.

## Service measurements

One RTX 5060 Ti, the same [W4A16 deployment](../a16.json) and a fresh
service for each row. Each cell gives median TTFT in ms and subsequent
tokens/s. Each run includes five measured requests per length and ten
warmups per length. The same 720 generated IDs and log probabilities
were checked in every run, including warmups.

| Run in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| origin1 | 170.24 / 57.56 | 717.64 / 53.18 | 2416.37 / 47.48 |
| adapt1 | 178.04 / 52.43 | 738.88 / 52.83 | 2386.13 / 44.23 |
| adapt2 | 195.69 / 49.38 | 751.57 / 52.30 | 2415.04 / 42.09 |
| origin2 | 193.16 / 48.64 | 936.31 / 40.76 | 2887.30 / 41.05 |

The 512-token median fell 1.3% and 16.4% in these pairs. The size of
the effect is uncertain. Decode and the 128-token bucket moved in both
directions. Both short-input medians increased, even though the worker
used the small wave in both arms. This comparison does not establish
parity with Flare.

## Choosing the policy

The earlier wide1, base1, base2, wide2 series widened BF16 batches above
16 assignments regardless of density. The separate CUPTI traces compare
this trial with the control. Device kernel sums exclude idle gaps and
transfers. Do not interpret the gap difference as a kernel speedup.

| Prompt | Control launches | Wide launches | Control kernel ms | Wide kernel ms |
|---|---:|---:|---:|---:|
| 16 | 3,073 | 2,371 | 72.48 | 74.23 |
| 128 | 23,037 | 17,421 | 507.97 | 506.12 |
| 512 | 91,485 | 69,021 | 2074.20 | 2050.93 |

The shortest bucket lost kernel time. The density rule keeps short
requests on the original schedule. The 512-token device span fell by
640 ms but idle time accounted for 616 ms of the difference.

## Reproduction

Use `bash check.sh` in this directory to recompute timing reports and
check trace totals. Run [the previous service procedure](../) with
the same installed plan. Control is cebacc57. For the earlier wide
trial apply the decompressed [patch](wide.patch.gz) to that revision.
In the [build hashes](binaries.sha256) hint denotes that earlier trial
and adapt denotes the density rule. For fresh kernel reports run
`bash kernels.sh device.json WORKER.tsv` after the
[device capture](../../../../../benchmarks/decoder_panel/q4-speed/).

## Answer regression

The adaptive worker ran both frozen panels with five raw alternatives
per token. All 768 submitted input vectors matched the frozen panels and
all emitted tokens matched the prior W4A16 run. The archives omit input
text and token vectors. Run `bash "$tool/run-q4.sh" "$HOST" "$DEPLOY"
"$PANEL" --top-five` with the [panel client](../../../../../benchmarks/decoder_panel/questions/).
After verifying the input IDs, use `jq -c 'del(.input_ids)'` to reproduce
the archived format.

| Split | Same answer | Correct | Missed from Flare pass 1 | Missed from pass 2 | Missed from both | Correct token ranked second / third on common misses |
|---|---:|---:|---:|---:|---:|---:|
| Development | 384 | 245 | 17 | 15 | 10 | 9 / 1 |
| Holdout | 384 | 248 | 17 | 15 | 12 | 10 / 2 |

All 22 common misses had a positive log probability gap between the
emitted token and the correct answer. The [two independent reference
passes](../../reference-repeat/) disagree with each other on 57 IDs.
Both sets of misses remain open. The data cannot attribute the gap to
a single precision or execution choice.

[Scored continuation](resume.json) reproduced all 16 IDs and log
probabilities at input lengths 16, 128, 512, 513 and 1009 when split
into 1, 7 and 8 generated tokens. The original checkpoint passed
`verify-input.sh` after this series.
