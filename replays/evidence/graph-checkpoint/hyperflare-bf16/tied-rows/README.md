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

## Live paired 0.8B, mandatory budget only

We ran the independent Hyperflare 0.7.8 service twice, restarting between
captures. The [greedy BF16 configuration](../fused-release/) had scheduler
cost disk caching disabled. Both captures used the same pair from
[AxonMill](https://github.com/WarpFoundry/AxonMill/tree/5cad2c2),
produced by `axonmill hybrid-bundle "$SOURCE" "$PAIR" --capacity 1024 --paired`.
All 1,504,791,232 model bytes matched the peer shards. Both local imports
received a mandatory planner budget of 1954 MiB. This is an explicit limit.
Default deployment on an otherwise free GPU would enable extra views.

Run from the repository root with a verified, running local peer. Use a
new output directory per capture.

```sh
ev=replays/evidence/graph-checkpoint
bash replays/benchmarks/decoder_panel/run-paired.sh --base-only \
  "$HOST" "$PAIR/pt2" "$PAIR/onnx" "$PEER_WEIGHTS" "$PORT" \
  "$ev/hyperflare-baseline/samples.json" "$QUESTIONS" \
  "$ev/hyperflare-bf16/greedy/source.json" "$OUTPUT" "$PEER_PID"
```

Run `bash check-live.sh "$QUESTIONS"` here to recompute both reports,
including the historical answer floor. A failed capture yields exit code 1
even if a later capture passes. The first capture uses the 69 previous
captures plus both entries from the earlier package's fourth run. The
second adds both entries from this first capture. The question set was
used in development. The paired test covers timing, answers, score
repeatability and sampled memory. It does not retest the full release
archives or the peer's internal device intervals.

**Both captures failed the joint score-repeatability gate.** All four
quality traces have identical choices and identical local log probabilities.
The peer assigned different log probabilities to the same greedy choices
in the two graph trials within each capture.

| Capture | Latency checks | MuxRT vs peer correct | Required lost | Peer score drift IDs | Worker vs peer (MiB, 10 ms sampling) |
|---|---:|---|---:|---|---|
| [1](run-1/report.json) | 24/24 | 109 vs 106 | 0 | 4896, 4832 | 1648 vs 1658 |
| [2](run-2/report.json) | 24/24 | 109 vs 106 | 0 | 4832 | 1648 vs 1658 |

The ranges below span eight medians per length across both captures and
both graph imports. Each judgment compares the corresponding rounds.

| Input | Local first ms | Peer first ms | Local decode 15 ms | Peer decode 15 ms |
|---:|---:|---:|---:|---:|
| 16 | 4.76–5.34 | 9.66–10.29 | 55.31–55.61 | 62.44–62.60 |
| 128 | 6.04–6.81 | 9.89–10.50 | 55.63–55.72 | 62.54–62.81 |
| 512 | 15.91–16.67 | 16.62–17.40 | 56.94–57.15 | 62.67–62.84 |

### Throughput policy control

Changing only the peer's scheduler policy to `--scheduler-policy throughput`
did not resolve the score drift. [First restart](throughput/run-1/report.json)
and [second restart](throughput/run-2/report.json) each passed 24 latency
checks and retained all peer answers, but failed repeatability on ID 4832
(559 input tokens). All eight traces across the two policies agreed on
every answer ID and local log probability. The two peer log probabilities
for 4832 differed within each throughput capture. The evidence does not
identify the cause. Only five of the 384 prompts exceed 512 tokens.

Run `bash throughput/check.sh "$QUESTIONS"` here. The script verifies the
same host, client, workers, inputs and peer binary as above and recomputes
both negative verdicts. Expect exit 1. These controls are separate from
the default-policy timing ranges.

The [fresh-process comparison](../isolated-starts/) checks the same workload after starting a separate Hyperflare process for each import.
