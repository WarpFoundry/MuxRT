# Experimental mixed MoE matrix path

This SM 120a build reproduces the [routed activation experiment](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-activation/) from the current source tree. Use a separate plugin directory. The default build keeps its original execution policy.

The [cache audit](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/cache-bindings/) checks the uniform worker’s routed weights and scales after forced promotions.

```sh
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
bash extensions/mixed-moe/build.sh --experimental-matrix ./matrix-plugins "$e/pinned-preload/plan.json"
bash extensions/mixed-moe/check-plan.sh ./matrix-plugins "$MODEL"
bash extensions/mixed-moe/check-matrix.sh "$MODEL" "$LAYOUT" "$DEVELOPMENT_JSON"
```

Add `--full-scores` before the model path to compare the entire development vocabulary with the [frozen FP32 digest](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/sequence-schedule/).

The regression uses CUDA 13, the original nine Qwen4 FP4-Local shards, the matching layout and the frozen development panel. It checks the request and plan hashes, then compares winning token IDs, scores and cache counters for 384 single-token and 45 multi-token requests. Timing is excluded. The preloaded plan needs substantial host memory. The test uses a 20 GiB systemd user scope with swap disabled for inference.

Long prefill uses block-scaled MXFP8 and BF16 matrix instructions. Expert groups reuse decoded FP4 fragments for up to 32 jobs. The worker requires BF16 expert activations. It favors larger expert IDs on BF16 ties and rounds the routed activation and weighted output differently from the default build. This also affects decode. The checkpoint, packed weights and stored scales stay unchanged.

The prototype answered 249 of 384 development questions correctly. Six misses were correct in both Flare runs. Reproducing these outputs only checks implementation consistency. The accuracy and paired performance gates remain open.

## Installed arithmetic policy

The build writes `compute_mode` next to the execution plan in the plugin descriptor. The default worker uses the original untagged descriptor. Matrix and gate replay workers require `experimental-matrix` and `experimental-gate-replay`, respectively. Rebuild the worker and descriptor together when updating an older experimental installation. A mismatched descriptor fails inspection and startup. The offline plan and checkpoint do not change.

For the matrix build above, use a new deployment directory and the same CUDA device for all checks.

```sh
export MUXRT_MODEL_PLUGINS="$PWD/matrix-plugins" MUXRT_LOCAL_STORAGE=reference
"$HOST" import "$MODEL" "$DEPLOY" --context-tokens 2048 --max-sessions 1
bash extensions/mixed-moe/check-lengths.sh "$HOST" "$DEPLOY"
bash extensions/mixed-moe/check-cancel.sh "$HOST" "$DEPLOY"
bash replays/benchmarks/decoder_panel/check-resume.sh "$HOST" "$DEPLOY" --scores
```

Length and cancellation checks with this mode require the pinned preload plan. They use the [earlier matrix service](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/mixer-schedule/) for the three fixed warmup prompts. The resume check independently compares uninterrupted output and scored continuations from the installed worker.

## Uniform reductions across prefill and decode

Use `--uniform-matrix` to test a fixed reduction order on the same SM 120a hardware. This experimental build has its own descriptor tag, `uniform-matrix`. It keeps the original BF16, MXFP8 and NVFP4 operands. The same normalization, mixer reduction chains and matrix projections apply to single tokens, full chunks and partial tails. Tile sizes still vary. Rebuild in a separate plugin directory.

With preloaded first-route experts, the uniform worker can exchange provisional GPU slots directly with aligned mapped host images. Run `bash extensions/mixed-moe/check-experts.sh --uniform-promotions "$MODEL" "$LAYOUT"` to verify displaced weights and scales. See the [paired measurements](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/mapped-promotion/).

```sh
bash extensions/mixed-moe/build.sh --uniform-matrix ./uniform-plugins "$e/pinned-preload/plan.json"
bash extensions/mixed-moe/check-plan.sh ./uniform-plugins "$MODEL"
bash extensions/mixed-moe/check-uniform.sh "$MODEL" "$LAYOUT"
```

For a checkpoint-free comparison against independent projections, run `bash extensions/mixed-moe/check-fanout.sh`. It checks 27 combinations of destination widths and prompt lengths, including partial tiles and padding around each output. The [shared-input measurements](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/matrix-fanout/) cover the full worker.

The uniform check builds a fresh worker and a direct stream harness. It checks all vocabulary scores after each incremental step against a fresh full-history pass. See [measurements and limits](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/matrix-history/). This mode changes numerical results compared with the original matrix experiment. Neither experimental policy has passed the Flare accuracy requirement.
