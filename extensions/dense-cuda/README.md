# Native checkpoint plugins

The product discovers one directory per plugin in the installed `plugins/`
directory or in `MUXRT_MODEL_PLUGINS`. The directory name is opaque. The
distribution's optional `default.json` pins a set of file digests and named
download roots for `@default`. Local checkpoint discovery does not read it.

## Text adapter ABI 1

1. The CLI reads the checkpoint's `config.json`. Exactly one installed
   `plugin.json` must match `model_type` and the single entry in
   `architectures`. Each profile supplies `abi`, `model_type`,
   `architecture`, `prefix`, `suffix` and a string array `stops`.
   The text adapter tokenizes prefix, user text and suffix together with the
   checkpoint's `tokenizer.json`. Stop markers must exist in that vocabulary.
2. The trusted executable `worker --inspect CHECKPOINT PLUGIN_JSON` validates
   configuration, data types, dimensions, file layout and required parameters
   without reserving a GPU. Return a single JSON object on stdout with
   `files` (flat data filenames including `config.json`) and `target` (the
   native CUDA plan settings). Fail with nonzero status and a diagnostic
   on stderr. Inspection must never load code from the checkpoint.
3. The product creates a regular [model package](../../docs/model-packages.md)
   in a private staging directory. It copies the installed worker and profile,
   links the data, and sets the executable entry itself. No model repository
   scripts or templates are evaluated. Keep both the plugin directory and
   deployment cache private. Executable plugins run with the user's permissions.
4. On activation `worker` with no arguments speaks the existing native model
   protocol. The CLI calls the standalone SDK. Imported deployments can also
   use the shared service. The request task is `generate`. Input contains
   `input_ids`, `max_new_tokens` and optional `stop_ids`. Output contains
   `token_ids`. Stopping includes the generated stop token. The chat adapter
   hides special tokens when decoding.

To support a new layout, install a separate directory with its own worker and
descriptor. No engine edits or changes to the default recipe are required.
These two profiles share one implementation. The `qk_norm` flag is private to
this implementation. A different plugin can implement its own forward and
state transitions. Other task types continue to use the general package ABI.

## Dense CUDA worker

The Qwen3 profile normalizes queries and keys. The plain profile is for
SmolLM2-Instruct's Llama layout and chat format. Do not infer compatibility
with all Llama checkpoints from an architecture name. The loader requires
BF16 rank-one and rank-two tensors, bias-free projections, standard split-half
RoPE and SiLU. It checks offsets and exact required parameter shapes before
loading weights through an 8 MiB staging buffer. Activations and the paged KV
cache are FP32. `model.embed_tokens` supplies the readout when embeddings are tied.

The native generation runner owns two sessions, 1,024 positions per session,
16-token pages and eight-token prefill chunks. The attention kernel receives
a packed page-ID view. Decode batches can contain two requests. The shared
scheduler owns admission and can reduce concurrency. The CUDA worker reserves
weight bytes, both cache planes for every layer and 768 MiB of headroom. The
CPU reservation describes the worker, excluding the client and disk cache.
Aligned BF16 matrices are rearranged in GPU memory during load. Each warp
reads eight weights per lane at once and reuses the row for up to eight
input tokens. Other widths retain the scalar path. Disk weights are unchanged.
See the [session and resident benchmarks](../../replays/evidence/native-stock/README.md).

## Verification

Build the archive using the [quick start](../../README.md#quick-start). Extract
it and set APP to its root. The optional numerical test also needs g++, OpenMP,
nlohmann JSON headers and jq. It checks eight greedy tokens for a fixed input
using serial dense FP64 attention and an independent CPU forward. It shares
the checked tensor reader with the worker.

```sh
python3 -m tests.plugins.native_paged_attention  # optional development harness
export MUXRT_CACHE="$HOME/.cache/muxrt/.muxrt-cache"
extensions/dense-cuda/tests/check.sh "$APP" ~/models/Qwen3-0.6B qk-norm
extensions/dense-cuda/tests/check.sh "$APP" ~/models/Qwen3-4B qk-norm
extensions/dense-cuda/tests/check.sh "$APP" ~/models/SmolLM2-135M-Instruct plain
```

See the [hardware replay](../../replays/evidence/native-checkpoint/README.md)
for the original inputs, measured discrepancies and the two-session check.
