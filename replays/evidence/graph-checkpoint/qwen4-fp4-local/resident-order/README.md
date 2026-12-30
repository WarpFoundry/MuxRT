# Scheduling permanent expert hits on RTX 5060 Ti

Keep the original dispatch order. The first trial submits all permanent
GPU hits before other experts. It regressed median client time to first
token at every length in both comparisons. The second trial interleaves
the two queues in proportion to assignment counts. It ran during other
host activity including a reference toolchain build. Its large outliers
prevent attributing the changes to scheduling. Neither trial changed
single-token decode, first-use placement, LRU acquisition order, rank
reduction or the original checkpoint.

## Client measurements

Each process ran five rounds with two warmups per length per round. Cells
show median TTFT in ms and decode tokens/s across 15 intervals, in process
order. All 360 requests reproduced the archived 5,760 token IDs and log
probabilities. The source manifest passed after testing. No Flare timing
or accuracy claim follows from these internal trials.

| Process | 16 tokens | 128 tokens | 512 tokens |
|---|---:|---:|---:|
| base1 | 142.22 / 55.32 | 519.65 / 58.48 | 1616.15 / 56.92 |
| ready1 | 228.95 / 55.58 | 630.91 / 59.31 | 1725.69 / 55.46 |
| ready2 | 145.47 / 46.50 | 555.72 / 49.78 | 1685.90 / 56.04 |
| base2 | 143.05 / 60.33 | 503.48 / 60.05 | 1606.67 / 59.01 |
| mix1 | 230.22 / 52.91 | 652.92 / 38.93 | 1991.14 / 38.05 |
| base3 | 166.90 / 49.18 | 608.92 / 43.66 | 1779.57 / 47.44 |
| base4 | 145.62 / 49.06 | 522.85 / 58.80 | 1611.47 / 54.15 |
| mix2 | 163.90 / 41.53 | 767.04 / 20.12 | 7829.31 / 47.79 |

## Separate GPU captures

All three traces recorded 65, 169 and 494 expert uploads per prefill.
At 512 tokens each transferred 883,816,448 bytes from host to device
including other uploads. GPU idle time went from 274.20 ms on base to
515.76 ms on ready and 707.54 ms on mix. Gaps immediately following
expert uploads fell from 76.71 ms to 13.12 ms on ready, but those
immediately preceding uploads rose from 88.79 ms to 398.08 ms.
These adjacent activities do not establish the cause of a gap.

Build d95efabf with the [A16 plan](../routed-batches/a16.json) and follow
the [service and trace procedure](../tile-policy/). Apply each decompressed
patch separately. Capture base and ready before base1 and mix before mix1.
Use [gaps.sh](../route-overlap/gaps.sh) on each device summary and trace.
Run `bash check.sh` here to verify service outputs, device accounting,
transfer counts and the shared native expert regression result. The logs
use GPU-0 in place of hardware identifiers.
