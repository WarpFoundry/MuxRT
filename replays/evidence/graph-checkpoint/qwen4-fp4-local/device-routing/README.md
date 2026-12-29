# Device-side expert ranking · RTX 5060 Ti · 2026-12-29

The [compact placement](../compact-residency/plan.json) is unchanged.
[The installed worker](https://github.com/WarpFoundry/MuxRT/commit/a5083d15)
uses a warp to rank up to 256 experts per row. Ranking uses BF16 scores
with the smaller ID winning ties, including signed zeros. A nonfinite
score anywhere in the row fails the request. For this checkpoint, eight
packed scores with IDs and one shared score take 36 bytes per row,
compared with 1,028 bytes for 257 FP32 values. One blocking return to
the host per active layer remains. The CPU keeps the original exponential
and normalization order and owns expert replacement.

The shared expert runs in tiles of up to eight rows. Its work is queued
before the CPU prepares the routed cache schedule. Shared and routed
projections reuse the same stream-ordered buffers. Single rows with up
to 16 selected experts pass coefficients as kernel arguments and sort
only the winners for cache lookup. The final reduction retains rank order.

## Five-round service measurements

Each cell reports median TTFT in ms and decode tokens/s, computed as 15
divided by the median seconds between first and last ID. Each round
included two warmups per length followed by one measured request per
length. Every build reproduced all 720 output IDs and their reported
log probabilities. Sampled peak worker VRAM was 14,274 MiB in each run.

| Build | 16 input tokens | 128 input tokens | 512 input tokens |
|---|---:|---:|---:|
| [Previous worker](../compact-residency/compact-five.json) | 225.71 / 48.93 | 1,185.65 / 48.36 | 4,534.84 / 40.81 |
| [Device ranking and final-layer waves](rank-five.json) | 215.85 / 49.13 | 1,202.59 / 46.10 | 4,554.81 / 39.54 |
| [Add early shared tiles](share-five.json) | 227.84 / 48.67 | 1,126.99 / 49.05 | 4,297.73 / 39.04 |
| [Add single-row arguments](single-five.json) | 223.40 / 49.34 | 1,105.58 / 49.44 | 4,288.09 / 42.34 |

Runs were sequential and subject to variable host load. Small differences
may be noise. Outliers remain in the [full final run](single-five.jsonl.gz)
and [resource samples](single-five-resources.jsonl.gz). The Flare values
in the summaries come from an [earlier unmatched run](../flare-local/).

## Frozen accuracy replay

The final worker was rerun on the [development](questions-resources.jsonl.gz)
and [holdout](holdout-resources.jsonl.gz) panels. [All 768 responses](accuracy.json)
matched the previous A4 worker byte for byte, including inputs and answer IDs.
It answered 246/384 and 247/384 correctly. A repeat comparison to the
[archived Flare probe](../flare-local/) found 18 and 19 questions respectively
where only the highest-scoring returned Flare token was correct. This remains
a diagnostic comparison with unmatched runtime settings. Peak sampled VRAM
was 14,274 MiB. Worker RSS high water reached 6,500.17 MiB. The checkpoint
identity matched again after both panels.

## Checks

Run `bash check.sh` here to compare all three service logs to the prior
worker, recompute the timing summaries and check the [scored continuation
samples](single-resume.json) and [A4 recomputation](single-stream-a4.json).
The [BF16 activation replay](single-stream-bf16.json) uses the original
packed weights. [Expert checks](single-experts.json) include eviction
and host restore. The same test executable checks 36 router rows across
six expert counts, including ties, invalid inputs and partial warps.
[File checks](verified.txt) covered all 21 assets.

Use the [build procedure](../batched-prefill/#reproduction) with the
compact plan linked above and `probe-muxrt 5`. [Worker and client
hashes](binaries.sha256) identify the three builds. The two intermediate
builds can each be reproduced from b39657ca by applying only the corresponding
[ranking patch](rank.patch.gz) or [shared tile patch](share.patch.gz)
with `gzip -dc FILE.patch.gz | git apply`. Use the [native verification
commands](../vector-projections/#validation) with the final worker.
