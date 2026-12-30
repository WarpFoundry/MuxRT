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
historical request used temperature 0, top-k 1 and top-p 1. Both engines returned 11751 and 13.
Flare then sampled 11751 even though token 561 had a higher raw score.
MuxRT selected 561. Flare accepted one draft in this request. The strict
clients now use [positive-temperature top-1](../../../../benchmarks/decoder_panel/q4-speed/#when-the-signed-core-clamps-sampling). The signed profile still rejects top-k 1 and top-p 1.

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

## Five-round service diagnostics

Each process ran five rounds of the same nine prompts. Each round had two
warmups per length and one measured request per length. The table shows
the median time to the first ID and 15 divided by the median seconds from
first to last ID. All requests generated exactly 16 tokens.

| Prompt | Flare TTFT (ms) | MuxRT TTFT (ms) | Flare decode (tok/s) | MuxRT decode (tok/s) | Flare drafts accepted / offered across measured requests |
|---:|---:|---:|---:|---:|---:|
| 16 | 91.01 | 683.15 | 61.91 | 25.60 | 14 / 31 |
| 128 | 207.02 | 4,539.24 | 58.50 | 26.36 | 12 / 30 |
| 512 | 286.98 | 17,831.80 | 63.52 | 23.91 | 17 / 28 |

The [Flare service](flare.jsonl.gz) stayed warm after the quality panel.
It used SSE over loopback and up to one draft per step. The
[MuxRT service](muxrt.jsonl.gz) ran later over stdio, with no speculation.
The MuxRT client build added a multi-round loop after the Flare capture.
[Binary hashes](binaries.sha256) identify the clients as `q4-speed`
for Flare and `client` for MuxRT. Neither the decoding policy nor process
order was matched. The same prompts do not imply the same generated IDs.
These are client windows. No matched device prefill claim can be made.

| GPU process | Sampled VRAM peak (MiB) | RSS high water (MiB) |
|---|---:|---:|
| [Flare](flare-resources.jsonl.gz) | 15,266 | 10,719 |
| [MuxRT worker](muxrt-resources.jsonl.gz) | 11,714 | 8,946 |

Flare samples include startup and quality requests. MuxRT worker figures
exclude the host process. GPU UUIDs in public records are replaced by GPU-0.
The original checkpoint passed the same digest check after MuxRT exited.
From this directory reproduce [the summary](speed.json) in Bash with

```bash
bash ../../../../benchmarks/decoder_panel/q4-speed/probe-report.sh \
    <(gzip -dc flare.jsonl.gz) <(gzip -dc muxrt.jsonl.gz) | cmp - speed.json
```

## Screen a deployment before timing

Run from this directory with the trusted Flare executable and a verified
publisher profile. The filter reads inspection JSON without executing the
model or changing the trust store.

```bash
set -eo pipefail
inspect_core() {
  "$FLARE" inspect "$CORE/model.safetensors" --publisher-keys "$CHECKPOINT/publisher.json" \
    --deployment gb202-tp1-pool --json --all
}
inspect_core | jq -es -f preflight.jq | jq -e '.eligible_for_live_check'
```

The [pinned report](preflight.json) returns false. The current single-rank
deployment lacks plain init, prefill and decode graphs. Its sampling contract
rejects top-k 1 and top-p 1. For the pinned revision run
`inspect_core | bash check-preflight.sh` to check the inventory and exercise
independent sampling and graph rejection cases. Each required phase must match
the signed graph kind and explicitly disable speculation with NO_DRAFT,
no draft or verification tokens and no draft cursor.

A positive screen permits further investigation only. The filter assumes
Flare 0.7.8 graph labels and a single rank. It cannot verify matching weights,
available memory, effective sampling or runtime counters. Keep the file checks,
live probes and quality tests. The independent launcher remains diagnostic.
