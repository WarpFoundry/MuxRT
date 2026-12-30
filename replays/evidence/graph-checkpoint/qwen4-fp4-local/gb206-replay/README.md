# Independent GB206 replay on the RTX 5060 Ti

**Diagnostic only.** Both passes missed the release requirement. Flare
changed its answer on 62 of 768 questions. MuxRT missed 20 answers that
were correct in both passes. The activation scale audit remains open.
See the [graph operand audit](operands.md) for the distinction between stored
activation vectors and the direct inputs of the W4A16 kernels.

| Frozen set | MuxRT | Flare pass 1 | Flare pass 2 | Flare correct, MuxRT wrong in pass 1 / pass 2 / both |
|---|---:|---:|---:|---:|
| Development | 245 | 247 | 240 | 20 / 12 / 9 |
| Holdout | 248 | 250 | 242 | 18 / 12 / 11 |
| Total | 493 | 497 | 482 | 38 / 24 / 20 |

Use [report.json](report.json) for individual question IDs. The 42
misses across either pass are the union of the two loss sets. Keep both
passes in order. Neither run was selected as an oracle. MuxRT answers
come from the [frozen A16 rows](../routed-batches/) reproduced by the
[unchanged worker](../tile-policy/). The native worker hash matches.
There was no new MuxRT question run for this comparison.

## Independent preparation

Flare 0.7.8 served a newly built local development core. Follow the
[export procedure](../local-greedy/#export-provenance) with Ignition
22853e75, Recipes 00a856a and FlashInfer f7d94d25. Require scalar
input scales only on the additional W4A16 routed expert projections
outside MTP. The original checkpoint has exactly 30,720 of these.
Use the recipe's pinned preparation dependencies, CUDA 13.2 and
liburing 2.8. Disable optional multi-node EP builds. The preparation
environment and signing key are separate from MuxRT.

The [inspection](preflight.json) found plain graphs and allowed top-k 1,
top-p 1, temperature 1. Use the [same audit commands](../reference-repeat/weights.md)
with this directory's pinned report and graph summary. The new build
has 667 symbols and 19 graphs. Its compressed payload and manifest
lengths differ from the previous 657-symbol core. Both exact combinations
are checked. The plain prefill and decode graphs contain W4A16 fused
calls and zero A4 quantize or A4 GEMM calls. The [resident tensor
summary](audit.txt) and complete resident search matched the earlier
audit. The scale check still fails on all 30,720 unit activation inputs.
The [startup log](startup.txt) confirms signature and stored data checks.

## Reproduction

Start the local development server with the [listed binary](binaries.sha256),
the publisher profile from the same export and an isolated trust store.
Review its fingerprint before first use. Supply an empty config file.
Use localhost exclusively.

```sh
"$FLARE" --config "$EMPTY" run "$CORE/model.safetensors" \
  --publisher-keys "$PUBLIC" --trust-store "$TRUST" --verify-weights \
  --deployment gb206-tp1-pool --offline --no-advertise \
  --host 127.0.0.1 --port 18873 --served-model-name reference \
  --max-concurrency 1 --mtp-draft-tokens 0 --kv-cache-limit 2048 --kv-cache-extend off \
  --prefix-cache-memory 0 --prefix-cache-disk-limit 0 --lossless-kv-compression off \
  --embedding-table-storage disk --embedding-table-cache-size 0
```

On a warm server after streaming diagnostics, run the
[development cycle and both panel passes](../reference-repeat/#replay)
without restarting. Use the development split for the cycle. The seven
prompts repeated twelve times each all showed different score vectors.
Three prompts changed their emitted ID. Run `bash check.sh` here to
rebuild the comparison from raw ID pairs and validate the cycle.

## Five alternating rounds

On one RTX 5060 Ti, each engine took five turns in a fresh process,
starting with MuxRT in rounds 0, 2 and 4 and Flare in rounds 1 and 3.
Every turn used the same two warmups and one timed request per length.
Each request generated 16 tokens. Both used a 2048-token context, one
session, no prefix reuse, zero drafts, temperature 1, top-k 1 and top-p 1.
The original input manifest passed again after the last process stopped.
The scale mismatch above prevents treating these results as acceptance.

Medians below use the [untraced client](pairs/report.json) for TTFT and
decode over the next 15 intervals. GPU spans come from a [separate
five-round CUPTI run](device/prefill.json). Each pair is MuxRT / Flare.

| Prompt tokens | GPU prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 194.86 / 98.39 | 192.77 / 106.50 | 47.04 / 54.59 |
| 128 | 638.28 / 160.44 | 714.35 / 156.71 | 46.08 / 55.45 |
| 512 | 2000.22 / 276.13 | 1986.48 / 281.97 | 51.12 / 57.40 |

The clients use different transports. Flare returns five scores to
verify ties while MuxRT returns the emitted token's score. The generated
sequences differed in 11 of 15 untraced timed pairs. Different continuations
can change decode work. Neither this difference nor launch-to-launch
variation is removed by the median.

Peak sampled process VRAM was 14,276 / 15,474 MiB. Peak sampled RSS was
2,918 / 19,346 MiB. The [250 ms samples](pairs/resources.json) include
MuxRT's client and descendants and Flare's service process tree. Five MuxRT
samples had incomplete process reads. Peak values use complete samples only.
The host grant and tier placement differ. Flare allocated a 16.88 GiB RAM
pool for offloaded experts.

### What the traces show

At 512 tokens MuxRT recorded a median 69,022 kernel launches and 843 MiB
of host-to-device transfers. Flare recorded 2,413 launches and 2,408 MiB.
Median GPU busy time was 1,439 / 251 ms. Median gaps between activities
totaled 569 / 25 ms. These are independent medians. Waiting alone cannot
explain the prefill gap. Inspect the grouped expert waves, projection
tiles and their launch counts together before adjusting cache quotas.
Activity includes copies and waiting kernels. A kernel launch count alone
cannot establish causation.

### Repeat the measurements

Build the [Rust client and observer](../../../../benchmarks/decoder_panel/q4-speed/)
and use the [A16 worker plan](../routed-batches/a16.json) with the original
shards. Launch each Flare turn as above. Run the observer on the MuxRT
client PID or Flare server PID and descendants. Each turn runs in a user
scope with 24 GiB memory and 1 GiB swap limits. Stop the server before
changing engines. For device captures inject the same CUDA tracer into
each worker as described in the client documentation.

Run `bash check-speed.sh /path/to/q4-speed` here to regenerate both client
reports and the paired device comparison. Each directory contains ordered
client records in `jsonl.gz`, process samples in `resources.gz`, Flare
snapshots and startup excerpts. Hardware UUIDs are replaced with GPU-0.
The numbered TSV files cover all activity overlapping the interval from
the first measured start to the last measured arrival per turn. They
exclude warmup and startup. The device report regenerated from these
slices matches the report from the full traces byte for byte.
