# Qwen4 FP4 request pressure on RTX 5060 Ti

Keep first-route placement and demand loading. A static-placement
experiment moved disk reads to startup and improved long-input TTFT,
but short requests and pooled decode regressed. The swap limit did not
explain the earlier variance on this machine. None of these measurements
qualifies as a Flare comparison.

## Two separate comparisons

Each cell gives median TTFT in milliseconds and subsequent tokens/s.
Each row pools ten measured requests per length. Each process ran five
rounds with two warmups and one measured request per length per round.
All 360 requests reproduced saved IDs and token scores. The original
checkpoint manifest passed before and after testing.

| Placement | Process group | 16 | 128 | 512 |
|---|---|---:|---:|---:|
| First route | normal | 114.25 / 61.51 | 371.35 / 60.88 | 1,131.03 / 60.42 |
| First route | noswap | 114.72 / 58.54 | 372.28 / 61.94 | 1,136.65 / 58.77 |
| Expert ID | lazy | 117.39 / 55.50 | 449.44 / 51.43 | 1,341.04 / 50.88 |
| Expert ID | eager | 176.86 / 48.43 | 469.84 / 45.40 | 1,078.13 / 48.70 |

The first series ran normal1, noswap1, noswap2, normal2. Each process
used the same [A16 plan](../routed-batches/a16.json), 18 GiB scope limit
and either 512 MiB or zero swap allowance. No post-request sample
reported swap consumption. The GPU median sampled SM clock ranged
from 2,805 to 2,820 MHz over all eight processes. That does not rule
out short clock changes, OS cache effects or competing work.

The second series ran lazy1, eager1, eager2, lazy2 with a 512 MiB swap
allowance. Both builds used [ID placement](id.json), removing only
the first-route field. The eager trial acquired all 10,240 experts
at construction to fill the preallocated GPU slots and host backing.
First-route ranks cannot be known before requests arrive. Compare
eager to lazy within this series. The service benefit of eager loading
under dynamic placement remains unmeasured.

## Cold response and measured I/O

First response is the first warmup's time to first token, including
worker startup after the request. It excludes import. Other columns
are medians for five measured 512-token requests in each process.
Counters include decode and the client. I/O stall time can overlap
GPU computation and cannot simply be subtracted from TTFT.

| Run | First response (s) | Storage reads (MiB) | I/O stall (ms) | 512 TTFT (ms) |
|---|---:|---:|---:|---:|
| normal1 | 61.05 | 166.53 | 144.00 | 1,126 |
| noswap1 | 29.74 | 169.22 | 152.92 | 1,125 |
| noswap2 | 30.37 | 170.57 | 153.43 | 1,139 |
| normal2 | 29.46 | 169.59 | 153.58 | 1,132 |
| lazy1 | 66.89 | 168.58 | 512.31 | 1,383 |
| eager1 | 71.09 | 58.56 | 90.64 | 1,079 |
| eager2 | 43.61 | 58.46 | 89.21 | 1,077 |
| lazy2 | 33.67 | 167.53 | 152.02 | 1,183 |

The two lazy processes read similar volumes but had very different
stall times. Eager raised peak sampled anonymous memory from about
5,557 to 6,735 MiB. Sparse input reads remain even after experts
are loaded. Each token selects 16 n-gram heads with separate weight
and block-scale rows. At 4 KiB per page, one distinct page per row
would touch 64 MiB over 512 tokens before counting embeddings. Page
sharing and cache hits vary. These counters cannot isolate lookup I/O.

## Reproduction

Use worker 357c71de and the [scope probe](../../../../benchmarks/decoder_panel/q4-speed/).
For eager, apply the decompressed eager.patch.gz to a separate checkout.
Import each build with the indicated plan, 2,048 context tokens and one
session. Run with one client and capture nvidia-smi in a separate scope
from before process creation until exit. Use local UTC+8 timestamps.

```sh
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,memory.used \
    --format=csv,noheader,nounits -lms 250
```

Run `bash check.sh` here to regenerate response, pressure and hardware
summaries from compressed logs. Hardware identifiers are normalized.
The sampled clocks cover only timed request windows. Storage medians
exclude endpoints other than three direct processes or a negative
delta. One measured sample in normal1 at 16 tokens lacked a stable
count. All timings remain included. Equal process counts alone cannot
prove stable identities. The recorded client digest precedes a source
formatting pass. No worker code from the trial is enabled.
