# W4A16 matrix dispatch on the RTX 5060 Ti

**Rejected for production.** The matrix path lost 31 previously correct
answers and gained 17. Keep the current [partial group scheduler](../route-tails/).
No worker, plan or model data is changed by this archive.

| Split | Current | Trial | Changed IDs | Lost / gained | Missed despite two correct Flare answers, current / trial |
|---|---:|---:|---:|---:|---:|
| Development | 245 | 232 | 37 | 20 / 7 | 9 / 17 |
| Holdout | 248 | 247 | 35 | 11 / 10 | 11 / 10 |
| Total | 493 | 479 | 72 | 31 / 17 | 20 / 27 |

Both runs used the original nine shards and [A16 plan](../routed-batches/a16.json).
The frozen [Flare passes](../gb206-replay/) are diagnostic. On questions
correct in both passes, the trial recovered four and lost eleven more.
See [report.json](report.json) for individual IDs. All 72 changes were
on prompts of at least 128 tokens. Each panel had 309 such prompts.

## What changed

Only wide W4A16 waves selected the trial. One warp handles 16 channels
and up to eight assignments to a resident expert. It reads E2M1 nibbles
and the original E4M3 scales directly. Their [exact block products](../exact-products/)
fit BF16. The warp reuses the native BF16 matrix primitive with FP32
accumulators, then applies the original global scale. No persistent
expanded weight buffer is created. The accumulation order differs from
the four-chain scalar reduction. This matters even with unchanged inputs.

A layer 19 replay at 127 rows stayed bitwise identical. At 128 rows,
215,776 of 262,144 output elements differed, with relative L2 error
1.284e-6 for both two-slot and 64-slot expert caches. The scatter checks
exercise one through eight jobs, partial and full waves and untouched
slots. The diagnostic patch records numerical drift where production
requires bit equality. A successful diagnostic run cannot pass that gate.
The scored pause/resume test passed within this worker. Five of the nine
trace sequences differed from the control. Six had different scores.

## GPU measurements

One CUPTI capture per worker, same measured prompt IDs. These are summed
routed projection kernel durations, excluding transfers, waits, activation
functions and the rest of the model. The controls are the previous
[tail capture](../route-tails/tail-waves.tsv). No client speedup is claimed.

| Input | Projection launches | Current (ms) | Trial (ms) |
|---:|---:|---:|---:|
| 16 | 626 | 28.940 | 28.904 |
| 128 | 1,250 | 143.824 | 68.901 |
| 512 | 4,994 | 526.043 | 217.464 |

## Reproduction

Run `bash check.sh` here to verify the answer comparison, trace totals,
score comparisons and numerical summaries. To rebuild, use a disposable
checkout of e7c2b370 and the absolute path to the patch from this directory.

```sh
gzip -dc "$PATCH" | git apply -
bash extensions/mixed-moe/build.sh "$PLUGINS" "$PLAN"
bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT" 2>errors.log
```

Import with context 2048 and one session. Use the [native client](../../../../benchmarks/decoder_panel/q4-speed/)
in MuxRT round zero with CUPTI, the 4096-byte output marker and
[waves.sh](../exact-products/waves.sh). Run the [scored resume check](../../../../benchmarks/decoder_panel/check-resume.sh)
and [question runner](../../../../benchmarks/decoder_panel/questions/run-q4.sh)
on both frozen splits. The ordered question IDs and input IDs were
compared to the source panels before saving predictions. The checkpoint
manifest matched before and after evaluation.
