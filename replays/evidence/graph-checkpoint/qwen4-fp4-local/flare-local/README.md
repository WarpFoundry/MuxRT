# Qwen4 FP4-Local on RTX 5060 Ti · 2026-12-29

Both engines generated text locally from the pinned checkpoint. **The
signed Flare 0.7.8 deployment cannot run the requested matched test.**
The sample below is useful for finding bottlenecks. It cannot be used as
a release verdict.

## Effective configuration

The [file checks](verified-files.txt) matched before and after Flare.
The server used the original signed `gb202-tp1-pool` core. All attempts
used one GPU, loopback HTTP, a private temporary trust store and no prefix
retention. The temporary store was removed after shutdown.

| Shared KV limit | Max drafts | Outcome |
|---:|---:|---|
| 2,048 | 0 | [Startup rejected](base.log). A prepared chunk needs 4,096 slots. |
| 4,096 | 0 | [Startup rejected](k4.log). No applicable init graph. |
| 4,096 | 1 | [Server ready](draft1.log). 23 graphs uploaded. |

The [signed graph summary](graph-modes.json) was grouped from
`flare inspect --json --all` by execution graph kind. Every text graph
has `speculation_enabled=true`. There is no conventional decode graph.
A one-token verification graph exists, but it does not provide a complete
non-speculative startup configuration.

The [service profile](service.json) fixes top-k at 20 and limits temperature
to 0.7–1.0 and top-p to 0.8–0.95. The [counters](metrics.txt) recorded
11 clamps for each setting. In the [first completion](smoke.json), the
request asked for greedy output. Both engines returned 11751 and 13.
Flare then sampled 11751 even though token 561 had a higher raw score.
MuxRT selected 561. Flare accepted one draft in this request. The strict
clients reject this profile before timing or scoring.

## Frozen single-token diagnostics

Each Flare request used temperature 0.7, top-k 20, top-p 0.95, seed 0
and five raw alternatives. All 768 replies had zero cache hits and zero
drafts offered. The raw top-1 column uses the highest reported log
probability, breaking ties by lower token ID. It does not describe the
sampled token. MuxRT used the archived 24-row A4 prefill and E4M3 KV
worker, greedy decoding and a 2,048-token context. Both clients submitted
the same frozen IDs. No model weights were modified.

| Split | Flare sampled | Flare raw top-1 | MuxRT greedy | Top-1 only correct | MuxRT only correct |
|---|---:|---:|---:|---:|---:|
| [Development](questions.json) | 231/384 | 239/384 | 246/384 | 18 | 25 |
| [Holdout](holdout.json) | 242/384 | 248/384 | 247/384 | 19 | 18 |

The two rightmost columns compare raw top-1 with MuxRT. There were seven
top-score ties on development and thirteen on holdout. Sampled tokens
differed from raw top-1 on 49 and 31 questions respectively. Keep raw
question streams private. The summaries record their SHA-256 digests.
See the [diagnostic commands](../../../../benchmarks/decoder_panel/questions/#signed-fp4-local-sampling-diagnostic).
