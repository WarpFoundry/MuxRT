# First token across incomplete BF16 projection tiles

A same-engine comparison on an RTX 5060 Ti 16 GiB. Each number is the
range of two medians in milliseconds, eight timed requests per median
after two warmups. The first two columns compare 128 input tokens. The
last two compare 143. Each request produces one token.

| Qwen3.5 | Original 128 | Grouped 128 | Original 143 | Grouped 143 |
|---|---:|---:|---:|---:|
| 0.8B | 6.34–6.43 | 5.90–6.78 | 17.22–17.36 | 16.65–16.76 |
| 2B | 11.82–11.89 | 11.81–11.90 | 42.98–43.20 | 40.04–40.76 |
| 4B | 29.80–30.43 | 29.84–30.20 | 254.20–254.21 | 104.29–104.39 |

All lengths from 128 through 143 were included. All 160 IDs and log
probabilities per size matched across all six passes, including warmups.
The grouped plan reduces 4B first-token latency at 143 by about 59%.
It still takes much longer than the aligned case. The 0.8B results
overlap or regress at some shorter lengths. These sequential runs do
not establish a speedup at every length. No Hyperflare measurement
was made for this sweep.

## Execution

The SM120 worker uses matrix multiplication on complete 16-row tiles.
Previously, each row in a partial tile walked all the weight columns
before the grid advanced to the next row. The new grid assigns adjacent
blocks to the same four output columns across rows. This favors cache
reuse while keeping separate FP32 accumulations and the original order
of each reduction. It uses the existing streaming path for eligible
widths and depths. Single-row decode, complete tiles and the fallback
for incompatible layouts retain their previous arithmetic.

A [rejected experiment](rejected.patch) gave each warp up to eight
partial rows. Despite reusing the weight explicitly, it slowed 0.8B
and 2B and took 140 ms at 143 on 4B. It was never enabled by default.

## Reproduction

Use the [same direct checkpoints and settings](../graph-workspace/),
full layer views, 1024 context, one session, no speculative decoding,
prefix reuse or pruning. Build the baseline from bf0b6f77 and the
grouped worker from d27ac834, both with
the default multi-architecture flags. Use the same 0.2.0 host for all
workers. The [hashes](binaries.sha256) identify the original, rejected
and grouped workers, host and Go sources in that order.

Rebuild the [solo client](../direct-2b-4b/solo.patch), apply
[client.patch](client.patch) to solo.go and build tails.go. Use the
original arguments and the 512-token samples clipped to each length.
Each pass uses a fresh service. The order was original, rejected,
rejected, original at each size, then two grouped passes at each size.
The JSON archives store the two originals first, then both rejected
passes and both grouped passes. Run `bash check.sh` to reproduce client
hashes, validate lengths and response equality, and print every median.

The [device tests](tiles.log) compare the grouped path to the scalar
reference at all 15 nonzero remainders, including mixed exponents and
ineligible shapes. Neither the timing client nor the CUDA test uses an
answer label to choose a path.

## Package and direct correctness

The [archives](archives.sha256) were built from a clean tree with the
changes in d27ac834 using decoder-only runtime and builder packaging.
The runtime passed the aligned-prefill smoke test. Its host and hybrid
worker matched the binaries used for the grouped runs. For each size,
the 848 [direct responses](direct.sha256) matched the uncompressed
[import replay](../../import-replay/) byte for byte, including the
384 questions in both orders and five split continuations. This retains
both earlier 2B answer losses and all four 4B losses.

Run `bash check.sh /path/to/archives` to check the package hashes as
well as the recorded timings and response hashes. To repeat on hardware,
import the original checkpoints with context 1024 and two sessions. Run
`check-fragments.sh` and `check-windows.sh` from
`extensions/hybrid-cuda` with the installed host, deployment directory
and `../../hyperflare-baseline/samples.json` from here.

The [partition reports](partitions.json) show 175 window requests and
16 two-slot requests per checkpoint. Every run matched the unsplit
output including the selected tokens and their log probabilities.
