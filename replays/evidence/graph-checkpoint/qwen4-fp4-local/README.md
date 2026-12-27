# Qwen4 FP4-Local · comparison pending

The [development plan](../../../../docs/development-plan.md#当前研发目标2026-12-27)
defines the completion criteria. This directory records starting conditions
on 2026-12-27. No paired performance or quality result exists yet.

| Check | Evidence | Status |
|---|---|---|
| Original checkpoint | All nine local shard SHA-256 hashes match the [NVIDIA source revision](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/tree/fffdb878884da620f04712f9f7c787ef8c5cd546). The local index lists 127,184 tensors and 34,306,570,716 bytes. | Source pinned |
| Flare 0.7.8 | No prepared model in the local Flare cache. Inspected the primary metadata for [gb202-tp1-pool](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local/tree/cd5461b6225dc207b1a819463d19f44febb35c28). | Missing companion files, signature and source-equivalence checks, runtime output |
| MuxRT | Host built from 837bc441 with the 73bcd188 runtime plugin bundle. Import returned `no installed native plugin for "qwen4_moe"` for `Qwen4MoeForConditionalGeneration`. | Native model integration open |
| Accuracy and performance | Both engines must generate under matched settings before measurements count. | Unmeasured |

## Read-only checks

Run from the repository root. Set CHECKPOINT to the original model directory.
Use the same directory before and after running each engine. The
[manifest](input.sha256) pins 21 local files including the exported model
configuration, scales configuration and tokenizer assets.

```bash
bash replays/evidence/graph-checkpoint/qwen4-fp4-local/verify-input.sh "$CHECKPOINT"
```

To repeat the import probe, set HOST to the MuxRT executable and DEST to
a fresh directory path outside the checkpoint.

```bash
MUXRT_LOCAL_STORAGE=reference "$HOST" import "$CHECKPOINT" "$DEST" --context-tokens 1024 --max-sessions 1
```

The prepared core's primary file has SHA-256
`8411ba85fdbc4040941baf9eaf386309c09f933784781074e1551b427a6e3755`.
The metadata-only probe was
`flare inspect model.safetensors --unverified --deployment gb202-tp1-pool --json --all`.
It reports the correct repository name, an empty checkpoint revision,
tiered expert offload and a DFlash2 draft configuration. This does not
authenticate the core, establish equality of target weights or tell us
whether speculation is active at runtime. Validate all three before
treating the deployment as a baseline. Keep the separate NVFP4 checkpoint
out of this comparison.
