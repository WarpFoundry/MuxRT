# Independent GB206 replay on the RTX 5060 Ti

**Diagnostic only.** Both passes missed the release requirement. Flare
changed its answer on 62 of 768 questions. MuxRT missed 20 answers that
were correct in both passes. The activation scale audit remains open.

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
