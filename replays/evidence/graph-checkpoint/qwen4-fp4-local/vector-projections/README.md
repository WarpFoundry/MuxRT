# Mixed projection execution · RTX 5060 Ti · 2026-12-29

[7dc38df9](https://github.com/WarpFoundry/MuxRT/commit/7dc38df9) processes four
adjacent weights per lane. It uses the original stored BF16, MXFP8 and
NVFP4 bytes and scales. Packed FP4 conversion uses CUDA's native E2M1
conversion when available. Eight lanes cover the 32 columns of one
original warp. The last two additions within each group operate on
registers and the final two combine the four groups. The order of the
original reduction is preserved. Full eight-row tiles still reuse
decoded weights across rows.

## Validation

The [earlier tiled worker](../batched-prefill/) and this worker used
the same [24-row plan](../tier-a4-plan.json). Run `bash check.sh` here to
verify all 720 output IDs and selected-token log probabilities in the
[five-round run](b4-five.jsonl.gz) and 144 in the [instrumented
run](instrumented.jsonl.gz). The [stream replay](stream.json) tested
chunked generation against recomputation. The [source check](verified.txt)
matched all 21 assets after the service run. [Binary hashes](binaries.sha256)
identify the tested executables.

Use the [previous build and import commands](../batched-prefill/#reproduction)
with `probe-muxrt 5`. From the repository root, run the following with
the original checkpoint and matching layout. The expert check includes
40 bitwise comparisons of vector and scalar projection results across
four precision paths, five widths and two alignments. It also exercises
cache eviction, partial waves and host restores.

```bash
bash extensions/mixed-moe/check-experts.sh "$CHECKPOINT" "$LAYOUT"
bash extensions/mixed-moe/check-stream.sh --kv-e4m3 --moe-a4 "$CHECKPOINT" "$LAYOUT"
```

## Service results

Each cell shows median first-token milliseconds and decode tokens/s
over five measured requests after two warmups per length per round.
Decode rate is 15 divided by median seconds from first to last output.

| Input tokens | Tiled worker | Vector worker |
|---:|---:|---:|
| 16 | 424.09 / 28.04 | 461.63 / 19.50 |
| 128 | 2,529.10 / 26.18 | 2,650.97 / 34.06 |
| 512 | 9,257.20 / 23.61 | 8,790.86 / 28.46 |

The [summary](b4-five.json) retains all rounds. Sample 9 took 3.94 s
between its first and last IDs. The [process observer](b4-resources.jsonl.gz)
recorded about 5 MiB of worker swap during this interval. The available
counters cannot attribute the stall to a specific cause. Peak sampled
worker VRAM remained 11,714 MiB. The earlier Flare measurements in the
summary use [different runtime settings](../flare-local/). These runs
do not establish parity, accuracy or a consistent end-to-end win.

## Separate CUDA activity runs

For the 128-token sample, summed projection kernel durations per decode
step changed as follows. The [before](before.tsv) and [after](after.tsv)
tables contain prompt length, family, launch count and total nanoseconds
over all 15 decode intervals. The routed family includes the last dense
NVFP4 expert projections. Copies, host waits, activation rounding and
other kernels are excluded from these projection sums.

| Family | Before (ms) | After (ms) |
|---|---:|---:|
| BF16 | 5.67 | 4.14 |
| MXFP8 | 13.31 | 6.09 |
| Routed | 7.58 | 3.44 |

For the 512-token prompt the [device trace](device.json) contained
3.826 s of summed prefill kernels, down from 5.512 s. The total span
increased from 9.008 to 30.829 s with 26.505 s outside recorded activity.
This is separate from service timing. To reproduce the breakdown run
`bash decode.sh device.json worker.tsv.zst` on the [captured activities](../../../../benchmarks/decoder_panel/q4-speed/).
The uncompressed TSV SHA-256 is
`b47d0be9c9f5c1f5b4e0bc3ad0cb805018a645b07a532fbc35f6d6a109c9da21`.
