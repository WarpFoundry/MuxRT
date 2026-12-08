# Full-width model packages through the MuxRT service

The 4B full-width packed BF16 release needs 8022 MiB of weight cache to retain the block weights and the complete tied output projection. The bounded package allowed 7900 MiB. Its projection streamed in chunks at every vocabulary call, transferring 15,256,780,800 bytes of weights in one additional warm 12-token request. With full residency that counter advanced by zero. Token IDs and text matched the historical worker run for every request. Embedding inputs still moved to the device.

The equal-grant crossover kept the resident allowance at 8534 MiB in both arms. Changing only the package's internal weight-cache allowance lowered the median of six warm requests from 2237.72 to 334.61 ms across two starts per arm. The original bounded manifest reserved 8412 MiB, so constructing a full-residency release from that manifest requires an additional 122 MiB before admission. The package remains subject to the engine's fixed per-model peak. All four runs used the current service and the same external model sources.

A separate crossover compared the pre-composition controller with the current controller on each identical release. Two independent starts per controller generated one first request and three warm requests each. Times are complete client calls in milliseconds. Cold calls are included in the raw files and can include first installation.

| Release | Pre-composition median | Current median |
| --- | ---: | ---: |
| BF16 base | 331.04 | 330.04 |
| Full-width packed BF16 | 336.66 | 334.14 |
| Pruned INT8 | 320.83 | 319.96 |

Release packaging at model repository commit a09b885 was checked independently through the same service for each variant. The packer derives required residency from tensor headers. The 4B BF16 forms both requested 8022 MiB, the INT8 package already fit its original allowance, and a separate 0.8B package requested 1436 MiB. Weight residency is selected when preparing the artifact and requires no model-specific scheduler logic.

From the external model repository run `python3 tools/pack.py --engine "$MUXRT_ROOT" --resident-weights "$WEIGHTS" "$PACKAGE" -- --gpu-only --context 512 --chunk 32`, adding `--variant "$VARIANT"` for packed or quantized arms. In the deployment select the package on GPU with prewarm disabled. Set MUXRT_MODEL_PYTHON to the worker interpreter and MUXRT_CACHE to a writable directory with enough space for installed weights. From the engine checkout run `python3 -m replays.benchmarks.stage_composition.chat_replay "$DEPLOYMENT" replays/evidence/stage-composition/4b-prefill/resident-service/input.json replays/evidence/4b/generation-fused.json "$SERVICE" "$RESULT" --trace-transfers`. Use the corresponding reference file for base or INT8. Transfer traces follow the timed calls. [Measurements](summary.json) · [All cold and warm responses](trials.json.gz)

An additional optimization reuses the resident vocabulary for embedding lookup. The [final model-worker comparison](../tied-embeddings/README.md) includes bounded input failures, transfer deltas and two clean launches of the installed full-width release.
