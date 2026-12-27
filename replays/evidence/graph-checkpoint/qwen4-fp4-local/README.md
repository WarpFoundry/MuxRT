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

## Original tensor access

[AxonMill a290d4a](https://github.com/WarpFoundry/AxonMill/commit/a290d4a)
produces a read-only layout from the nine original shards. The native
[reader](../../../../extensions/mixed-moe/layout.hpp) checks the shard headers
and index, resolves block, global and input scales by name and exposes row
reads without casting. It is an execution component under development.
There is no registered generation worker yet.

Create the layout with the [offline inspector](https://github.com/WarpFoundry/AxonMill/blob/a290d4a/docs/development.md#inspect-original-mixed-weights), then run the
command from MuxRT. Set LAYOUT to its absolute file path. The native
check requires a C++17 compiler, nlohmann/json.hpp, jq and GNU coreutils.

```bash
bash extensions/mixed-moe/check.sh "$CHECKPOINT" "$LAYOUT"
```

The checked layout covered 127,184 tensor descriptors and 32,047 mixed
matrices, including auxiliary tensors. The test independently extracted
seven rows and their scales from the original files. All 7,944 sampled
bytes matched. Substituting another expert's identically shaped scale in
a temporary layout failed validation. Payload hashes are checked by the
shell harness. The C++ reader checks metadata and ranges at open time.

## Sparse lookup replay

The [worker-side lookup](../../../../extensions/mixed-moe/lookup.hpp) consumes
the original bigram and trigram geometry and fetches selected packed rows
and block scales. It returns proposed history separately so a caller can
discard an interrupted step. Each sequence starts with fresh history.
The model's text EOS ID resets the preceding-token context.
The [reference recipe](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/ple.py#L759-L789)
describes the table ordering and lookup metadata.

Run the following check with the same inputs and build prerequisites.

```bash
bash extensions/mixed-moe/check-lookup.sh "$CHECKPOINT" "$LAYOUT"
```

The scalar check independently reads three geometry vectors from the
source shard. All 8,192 row indices matched for 512 synthetic IDs,
including adjacent EOS boundaries. The replay reached all 128 table
parts and returned 524,288 packed bytes and 65,536 scale bytes. The
original global scale was 0.0008544921875. Chunk widths 1, 16, 127,
128 and 256 matched one-shot indices, payload bytes and final history.
This covers addressing and transport only. Projection, model outputs
and GPU timings remain unverified.
