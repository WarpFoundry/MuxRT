# Local development core on RTX 5060 Ti · 2026-12-30

**Diagnostic only.** Flare 0.7.8 served an independently exported
GB206 core with drafting and prefix caching disabled. The same input
produced different top-scoring answers within a single server session.
The [NVIDIA deployment](../flare-local/) remains a separate reference.
Its signed files and the original nine source shards were left intact.

## Repeatability

Two development prompts were each sent 12 times before and after the panels.
All requests used the same token IDs, seed 0, temperature 1, top-p 1, top-k 1,
one output token and five raw scores. Every selected token had the maximum
reported score. Even excluding tied maxima, the winners can change.
Counters showed zero clamps and zero drafts. Each response reported zero
cache hits. The source of the variation is unresolved.

| Question | First batch, token ID × count | Second batch, token ID × count |
|---|---|---|
| 393 | 37 × 1, 38 × 7, 41 × 4 | 38 × 3, 41 × 9 |
| 212 | 37 × 10, 40 × 2 | 37 × 10, 40 × 2 |

A one-entry logprob list can omit the actual winner on ties. For example
Flare returned 38 and listed 37 at the same score. The diagnostic checks
that the emitted ID appears in the five entries with the maximum score.
The strict release client still requires its original one-entry check.

From this directory, validate the observations offline or use a separately
verified local development service bound to loopback and named `reference`.

```sh
jq -e -f repeatability.jq repeats.json | cmp - report.json
jq -e -f repeatability.jq retest.json
bash replay.sh "$PORT" "$DEV_PANEL" > new.json
jq -e -f repeatability.jq new.json | jq -e '.repeatable_ids'
```

## Single-pass diagnostics

| Frozen split | Local Flare | Archived MuxRT A4 | Correct only in local Flare |
|---|---:|---:|---:|
| [Development](questions.json) | 245/384 | 246/384 | 16 |
| [Holdout](holdout.json) | 248/384 | 247/384 | 17 |

The local build used the checkpoint's W4A16 routed path. The archived
MuxRT run used A4 routed prefill and A16 decode. The service root was
`Qwen4-35B-A3B-FP4-Local` with local ownership, 2,048 context and 512
prefill chunk. A disposable question client checked those fields and
requested five scores with seed 0. The release client's NVIDIA root
requirement remains in place. The reported loss counts use actual emitted
IDs, with no tie rewriting, reranking or selection across runs.

For [server timings](timings.json), the first six requests warmed the
three lengths twice. The next 15 used the remaining first five triplets
from the frozen speed panel. Each generated 16 tokens with five scores.
These were non-streaming requests on one warm server with no alternating
MuxRT rounds. Prompt time excludes client overhead and cannot establish TTFT.

| Input tokens | Median server prompt ms | Median decode tokens/s |
|---:|---:|---:|
| 16 | 148.14 | 52.68 |
| 128 | 317.12 | 55.24 |
| 512 | 700.42 | 59.96 |

## Export provenance

The independent offline environment used Ignition 22853e75,
Hyperflare Recipes 00a856a and FlashInfer f7d94d25. Local changes
were confined to the disposable preparation environment.

- Set sampling defaults to temperature 1, top-p 1 and top-k 1.
- Require all 30,720 extra scalar F32 input scales for W4A16 routed
  projections in the original Qwen4 MoE checkpoint.
- For single-device text-only tiered loading, budget resident tensors,
  the largest routed layer and 8 GiB of additional space. The previous
  16 GiB free-memory requirement exceeded the physical card's usable VRAM.
- Default tuning failed at `prefill512.ple.convolution` because the recipe
  supplied no representative benchmark. The functional run used the
  upstream option to disable tuning. No speed claim follows from this run.

```sh
ignition export "$SOURCE" --gpus 0 --max-concurrency 1 --prefill-chunk-size 512 \
  --mtp-draft-tokens 0 --enable-offload --offload-only --language-model-only \
  --compile-workers 1 --offload-predictor none --autotune-effort off
```

All 44 forwards compiled. The [signed graph inspection](preflight.json)
includes plain init, prefill and decode graphs. The development key is
local. Flare verified three signatures and 32.0 GiB of stored data.
Serving used 10 uploaded graphs, a 10.02 GiB VRAM pool, a 14.54 GiB
RAM pool and disk-backed embedding tables. Loading draft tensors at
export time did not enable speculation in the selected runtime graphs.

The original manifest passed `../verify-input.sh`. The native verifier
compares packed codes and block scales across all five routed segments.
It does not certify the remaining dense weights, global scale arithmetic
or execution precision. From the repository root, with the native JSON
headers on the compiler include path, run the following checks.

```sh
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
c++ -std=c++17 -O3 -I src/platform/native/include -I extensions/mixed-moe \
  "$e/verify-routed.cpp" -o "$TMP/verify-routed"
"$TMP/verify-routed" "$SOURCE" "$CORE_DIR" --gb206-native
```
