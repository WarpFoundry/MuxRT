# Qwen4 FP4-Local reference repeatability

**Diagnostic only.** The local zero-draft export still changes its
highest-scoring answer on identical inputs with Flare 0.8.0. The NVIDIA
deployment uses different graph, sampling and draft settings. Neither
comparison establishes release parity.

## Method

Same RTX 5060 Ti, loopback HTTP, concurrency one, a 10 GiB host pool,
disk-backed embeddings with zero table cache, prefix memory and disk
disabled, lossless KV compression off. Each request used a frozen input
ID vector, seed zero, one output token, ignored EOS and five logprobs.
The development service used top-k 1, temperature 1 and top-p 1. It
reported no clamping, cache hits or draft tokens. The NVIDIA profile used
top-k 20, temperature 0.7, top-p 0.95 and one configured draft. For that
profile the sampled ID and highest raw score can differ.

| Archive | Deployment | Requests | Questions with different top-five scores | Questions with changing unique maxima |
|---|---|---:|---|---|
| oldcold | NVIDIA 0.7.8 | 24 | 393 | 393 |
| old | NVIDIA 0.7.8 | 84 | None | None |
| newcold | NVIDIA 0.8.0 | 24 | None | None |
| new | NVIDIA 0.8.0 | 84 | 355 | None |
| newrepeat | NVIDIA 0.8.0 | 84 | None | None |
| dev8cold | Local 0.8.0 | 24 | 212, 393 | 212, 393 |
| dev8 | Local 0.8.0 | 84 | All seven | 212, 379, 393 |
| sync8cold | Local 0.8.0, blocking | 24 | 212, 393 | 212, 393 |
| sync8 | Local 0.8.0, blocking | 84 | All seven | 212, 379, 393 |

Cold runs sent question 393 twelve times, then 212 twelve times. The
first 0.7.8 recording retained scores and cache counts only, without
per-request draft or timing fields. The cycle repeated 393, 212, 220,
355, 602, 670 and 379 twelve times in order. Additional probes preceded
the 0.7.8 cycle. Warm-up and automatic VRAM pool sizes varied between
launches. These runs cannot isolate the effect of the version change.
Tied maxima are counted separately and excluded from unique winners.
The blocking runs used a separate launch of the same local core with
`CUDA_LAUNCH_BLOCKING=1`. Variation persisted. File digests for the
source checkpoint matched before and after both full panel passes.

The [GB206 audit](weights.md) records the local key's scope, graph
precision and scale discrepancy. The [NVIDIA profile](../flare-local/)
uses the original signed GB202 deployment. The [0.8.0 release](https://github.com/NVIDIA/hyperflare-inference/releases/tag/v0.8.0)
Linux amd64 binary used here had SHA-256
`a56f8f1785307582698129041ba15da952fd1a5e2e24dc38e4b2b4f386a6e144`.

## Replay

Run `bash test.sh` here for the offline comparison and rejection tests.
The live probe expects a separately authenticated service named
`reference` on loopback. Use a new isolated trust store per publisher
and verify stored data before testing. For local development select
`gb206-tp1-pool`, context 2048 and draft count zero. For NVIDIA select
`gb202-tp1-pool`, context 4096 and draft count one. The release client
continues to require the original publisher and sampling checks.

```sh
bash probe.sh "$PORT" development blocks "$PANELS/questions.json" > cold.jsonl
bash probe.sh "$PORT" development cycle "$PANELS/questions.json" > cycle.jsonl
for pass in first second;do
    for split in questions holdout;do
        bash probe.sh "$PORT" development panel "$PANELS/$split.json" > "$pass-$split.json"
    done
done
```

## Frozen panels

Both passes used the same development service in order, with no restart
or result selection. The [report](report.json) preserves each comparison
against [archived MuxRT IDs](../routed-batches/), including both directions
of answer changes. All four reference files contain only question IDs
and actual emitted token IDs. Scores below count exact correct answers.

| Split | Local pass 1 | Local pass 2 | MuxRT A16 | Reference ID changed | Correctness changed | Correct twice, A16 missed |
|---|---:|---:|---:|---:|---:|---:|
| Development | 243 | 240 | 245 | 36 | 21 | 10 |
| Holdout | 253 | 251 | 248 | 21 | 10 | 12 |
| Total | 496 | 491 | 493 | 57 | 31 | 22 |

A16 missed 34 correct answers from pass one and 30 from pass two.
The 22 common misses are a diagnostic intersection. Both complete sets
of misses still count. A4 missed 28 questions answered correctly in both
passes. None of these figures establishes non-regression or speed parity.
