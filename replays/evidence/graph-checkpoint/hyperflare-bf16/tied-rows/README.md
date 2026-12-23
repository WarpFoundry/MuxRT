# Tied BF16 storage on one RTX 5060 Ti

## Direct imports

One [worker](binaries.sha256) handled all three Qwen3.5 sizes. These
diagnostics used the 0.2.0 host, BF16, single concurrency, 1024 positions,
greedy top-1 and no draft, pruning or prefix reuse. The base plan keeps
one representation of the vocabulary matrix. The full plan also keeps
optional layer views. Both use the same weights and accumulation order.

| Size | Base MiB | Full MiB | Previous full MiB | Extra budget before → after (MiB) |
|---|---:|---:|---:|---:|
| 0.8B | 1648 | 2384 | unmeasured | 1087 → 720 |
| 2B | 3792 | 5776 | 6514 | 2719 → 1984 |
| 4B | 8338 | 13490 | 14388 | 6072 → 5153 |

The first three memory columns are sampled worker maxima. The last column
shows what the planner charges for optional views. This run sampled the
worker path every 50 ms with nvidia-smi. The [previous run](../resident-views/)
used a different sampling interval. Short peaks can escape sampling.

| Size | Base first (ms) | Full first (ms) | Base decode 15 (ms) | Full decode 15 (ms) |
|---|---|---|---|---|
| 0.8B | 4.91 / 6.06 / 15.86 | 4.79 / 5.96 / 15.77 | 55.39 / 55.70 / 57.07 | 48.81 / 49.11 / 50.04 |
| 2B | 10.40 / 12.03 / 36.14 | 10.27 / 11.91 / 36.18 | 132.72 / 132.96 / 134.51 | 112.41 / 112.58 / 113.45 |
| 4B | 23.53 / 30.01 / 85.59 | 23.53 / 29.87 / 85.71 | 327.83 / 328.03 / 329.98 | 272.78 / 273.13 / 276.06 |

Each triple follows input lengths 16, 128 and 512. We used just the first
timing pass of the [solo client](../direct-2b-4b/solo.patch) with six warmups
and eight samples per length. Run `bash check.sh` to recompute the medians
and check every token and log probability against the earlier 30 requests
per configuration. These measurements do not establish parity with a live
peer. In particular, the 4B first token at length 512 still exceeds the
archived peer range of 85.12–85.17 ms in both configurations.

The full direct plan at [cd0f87d9](https://github.com/WarpFoundry/MuxRT/commit/cd0f87d9)
also reproduced [all 848 responses](../../import-replay/) byte for byte at
each size, including both directions of the 384-question panel and five
split continuations. See [stream hashes](direct.sha256). The two lost peer
answers at 2B and four at 4B remain. On 0.8B, the base, first and full tiers
returned identical IDs at all 48 positions in the separate budget test.
The mixed-tile device tests covered eight shapes, both lookup methods,
classifier output and bounds on overflow. SM80 was compile-tested only.
