# Experimental mixed MoE matrix path

This SM 120a build reproduces the [routed activation experiment](../../../replays/evidence/graph-checkpoint/qwen4-fp4-local/routed-activation/) from the current source tree. Use a separate plugin directory. The default build keeps its original execution policy.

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
