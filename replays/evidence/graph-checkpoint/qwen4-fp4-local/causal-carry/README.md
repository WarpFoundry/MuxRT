# Carrying a partial recurrent tile across scheduler grants

Keep the current worker. The trial gained one correct answer overall and missed two more distinct answers that Flare got right. History consistency passed, but the development retention requirement failed.

| Development (384 questions) | Current uniform worker | 16-row trial |
|---|---:|---:|
| Correct | 247 | 248 |
| Lost from Flare run 1 / run 2 | 15 / 12 | 15 / 13 |
| Lost from both runs | 8 | 7 |
| Lost from either run | 19 | 21 |

The two archived Flare runs answered 247 and 240 questions correctly, covering 257 distinct correct answers. Of the trial's 49 changed predictions, 14 became correct and 13 became wrong. Among the 257 reference successes, the trial recovered eight, lost ten new ones and still missed eleven. All 39,482,880 recomputed FP32 vocabulary scores agreed across 42 histories.

| Input tokens | First step ms, control / trial | Decode tokens/s, control / trial |
|---:|---:|---:|
| 16 | 46.94 / 47.72 | 61.74 / 60.54 |
| 128 | 106.83 / 112.30 | 61.03 / 60.01 |
| 512 | 272.97 / 291.72 | 58.60 / 58.19 |

These medians use five direct samples per length and a [historical control](../mapped-promotion/). Eleven of 15 measured continuations changed. No paired Flare service comparison was attempted for this candidate.

The [trial](trial.patch.gz) implements a 16-row causal recurrence in a private CUDA uniform worker. Each request owns the last completed FP32 matrix and a bounded prefix of keys, corrections, updates, triangular coefficients and cumulative log decays for each head. The absolute position determines how many prefix rows are live. Only a complete tile updates the persistent matrix. A reset returns the position to zero, so stale prefix storage is never consulted. The scheduler and the model's weights, layouts and scales stay unchanged.

## State tests

The [split test](splits.cu) compares 65 schedules with one contiguous invocation on 65 rows. It fills the prefix and output storage with invalid bytes before each test. All 64 two-part splits and the token-by-token run produced identical 266,240 BF16 outputs and 524,288 FP32 matrix words. This checks the committed matrix at row 64 and the output of the first row of the next tile. The last incomplete prefix is exercised further by [full-model history replay](../matrix-history/), including nonaligned spans and continuation through 2,048 tokens.

The prefix costs 12,840,960 bytes per session across 30 layers. The [direct worker pool](pool.json) stayed within its existing allocation with both the live and recomputation sessions. This does not certify the installed service's memory envelope.

## Reproduction

From this directory, set CUDA_HOME and use the original checkpoint, frozen AxonMill plan and frozen 384-question development panel.

```sh
bash check.sh
bash splits.sh
bash ../recurrent-gain/replay.sh --causal-carry MODEL LAYOUT DEVELOPMENT.json NEW_OUTPUT_DIR
```

The offline check recomputes the [score](score.json) and [individual answer changes](changes.json). The GPU replay verifies the input digests, applies the patch to an isolated copy, runs all 471 requests in order and checks non-timing output against the archive. The measured worker is a diagnostic build. No holdout was opened.
