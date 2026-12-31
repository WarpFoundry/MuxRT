# Shared matrix fragments in long prefill

The 512-token native first step fell from 391.60 to 340.89 ms on the
experimental matrix path. The faster configuration still answers only
234 of 384 development questions correctly. Keep it out of production.

## Frozen development results

[Quality by path](quality.json) records misses separately for the two
[Flare runs](../gb206-replay/). Both counts the questions answered
correctly in each run but missed by that MuxRT configuration.

| Configuration | Correct | Missed first | Missed second | Both |
|---|---:|---:|---:|---:|
| Native control | 245 | 20 | 12 | 9 |
| Earlier matrix policy | 234 | 22 | 20 | 12 |
| Grid with wider expert groups | 234 | 22 | 20 | 12 |
| Earlier matrix with [router alignment](../router-order/) | 238 | 18 | 14 | 8 |
| Grid with router alignment and product rounding | 241 | 20 | 21 | 15 |

Grid reproduced all 384 earlier matrix winners and their scores. The
accuracy gap was already present before scheduling changed. The product
trial gained 18 and lost 15 correct answers relative to the router
alignment experiment. It lost 19 and gained 15 relative to the native
control. The holdout was excluded.

## What changed

Use the same original mixed Qwen4 FP4-Local checkpoint and the
[page-locked preloaded plan](../pinned-preload/) on the RTX 5060 Ti.
The control is the earlier [matrix trial](../matrix-prefill/) applied
to 24e14c95. It already uses block-scaled MXFP8 and BF16 matrix
instructions for long prefill. It did not pass the development gate.

* **Wide** coalesces up to 16 jobs per resident expert inside each
  224-job wave. Two independent eight-job products reuse each decoded
  weight fragment. The second product runs only with more than eight
  jobs. The two outputs retain their original slots. No job crosses
  a wave boundary. Each reduction visits the same K tiles in order.
* **Grid** adds a 32-channel by 16-row BF16 mixer tile. Four fragments
  share both sides of the product. Only aligned one- and three-part
  projections qualify. The four-way merge and narrow gates use the
  earlier implementation.
* **Product** builds on Grid and the [observed router order](../router-order/).
  Keep normalized probabilities in FP32 until multiplying by the original
  expert down scale. Round that coefficient and the unscaled down output to
  BF16 before multiplying, round the product to BF16, sum in rank order
  in FP32 and round once before combining with the shared branch. This is
  a hypothesis about intermediate arithmetic. The packed weights and the
  scale in the resident cache stay unchanged.

## Matched native timings

Fresh processes ran prior1, wide1, wide2, prior2 and grid1, in that
order. Each replayed 45 requests, with two warmups and one measured
request per length in each of five rounds. Medians are native first
step in milliseconds. The last column covers 15 intervals after the
first token on 512-token prompts.

| Run | 16 | 128 | 512 | Decode tokens/s |
|---|---:|---:|---:|---:|
| prior1 | 37.30 | 143.81 | 391.60 | 69.99 |
| wide1 | 37.46 | 138.96 | 345.52 | 69.77 |
| wide2 | 37.26 | 139.00 | 345.54 | 69.83 |
| prior2 | 37.25 | 144.50 | 391.99 | 69.87 |
| grid1 | 37.37 | 136.84 | 340.89 | 69.75 |

Wide reduced first-step time on all ten pairs at both 128 and 512 tokens.
Short prompts still use the original dispatch. All 225 requests matched
the earlier matrix worker on generated IDs, winning logits and cache
counters. This does not show equivalent quality to production or service
latency parity with Flare. Grid has one timing pass. Product has no speed
measurement. No combined speed and quality claim spans those two builds.

## Reproduction

Run `bash check.sh` to verify the archive. For the original mixed
checkpoint on SM120a set CUDA_HOME and run
`bash replay.sh MODEL LAYOUT DEVELOPMENT.json`. Use the original layout
and frozen development questions. The scripts rebuild from 24e14c95,
check the first-step and generation outputs against the archived
matrix trial, and verify the original input hashes before and after.
