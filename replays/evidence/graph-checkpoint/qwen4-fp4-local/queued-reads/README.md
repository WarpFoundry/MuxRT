# Reading routed experts ahead of upload

On the RTX 5060 Ti the clearest improvement was time to first token (TTFT)
at 16 prompt tokens. All four pairs of process medians improved there.
At 128 and 512 tokens only two of four process medians improved in each
case. This experiment compares MuxRT builds. It cannot establish Flare parity.

For prefill batches of at least eight rows with host backing and slots up
to 8 MiB, two tasks can read selected experts from the original shards.
They skip device and host hits. The dispatch thread still orders placement,
eviction and uploads. A failed read surfaces before eviction. The two
extra buffers total 3.375 MiB on this layout. Single-row decode is unchanged.

## Service timings

Use the [service procedure](../lookup-tiles/#reproduction) with the
[A16 plan](../routed-batches/a16.json), BF16 activations, FP8 KV and a
512-token grant. Each process ran five rounds with two warmups and one
measurement per length per round. Cells show median TTFT in ms and decode
tokens/s over 15 intervals. Rows follow launch order. Base is 25453afa,
pipe is the archived prototype patch against that commit, and queued is
the final implementation. See [binary hashes](binaries.sha256).

| Process | 16 | 128 | 512 |
|---|---:|---:|---:|
| pipe1 | 154.67 / 60.47 | 672.26 / 56.08 | 2310.46 / 47.95 |
| base1 | 170.98 / 57.99 | 702.15 / 55.84 | 2352.12 / 48.24 |
| base2 | 174.37 / 60.68 | 693.16 / 57.46 | 2353.84 / 47.77 |
| pipe2 | 153.07 / 60.82 | 685.07 / 55.88 | 2343.61 / 47.86 |
| base3 | 174.43 / 57.68 | 692.98 / 57.67 | 2334.57 / 48.18 |
| queued1 | 153.25 / 49.61 | 805.63 / 36.48 | 2659.41 / 41.74 |
| queued2 | 155.88 / 55.47 | 670.66 / 53.57 | 2356.67 / 49.12 |
| base4 | 176.25 / 40.19 | 753.04 / 49.06 | 2383.39 / 47.25 |
| queued3 | 155.4 / 55.53 | 664.64 / 53.61 | 2336.4 / 49.4 |
| base5 | 174.43 / 48.67 | 687.96 / 53.14 | 2387.87 / 46.7 |
| base6 | 173.16 / 55.63 | 720.76 / 51.63 | 2350.75 / 47.54 |
| queued4 | 158.86 / 60.1 | 850.7 / 43.66 | 2591.37 / 39.23 |

[Paired differences](paired.json) match queued 1–4 to base 3–6 by round,
sample and prompt, excluding warmups and the prototype comparison.
Across 20 pairs per length, median TTFT changes were −11.78, −20.06 and
−8.45 ms, with 15, 14 and 11 wins. Decode improved in 11 pairs per
length. The median paired change was below 1 ms in magnitude in all
three cases. Pooled decode time at 128 tokens rose from 282.28 to 290.80 ms.

## Validation

Separate [GPU captures](../../../../benchmarks/decoder_panel/q4-speed/)
ran queued then base between the second and third final pairs. Use the
4096-byte marker and [gap analysis](../route-overlap/gaps.sh). The device
identifier is anonymized. Both traces show 65, 169 and 494 prefill expert
uploads and identical H2D byte totals per length. Gaps before those uploads
fell from 72.82 to 40.50 ms at 16 tokens but increased at 128 and 512.
One capture per build cannot isolate the cause.

Run `bash check.sh` here to regenerate timing summaries and check the
archived results. All 540 responses including warmups matched the saved
greedy IDs and scores. For the [cross-build replay](../grant-order/#comparing-native-implementations)
select step 127 from the request generator. The 29 prompts at two output
positions matched across all 248,320 FP32 scores per position.
Run `bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from the
repository root for cache behavior including abandonment, out-of-order
access, read failure and recovery.
