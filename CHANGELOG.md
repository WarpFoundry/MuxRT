# Changelog

All notable changes are listed here. MuxRT follows [Semantic Versioning](https://semver.org/)
once it reaches 1.0. Before that, any 0.x release may change the worker ABI, the catalog and
manifest formats, the Rust SDK and the HTTP routes; the release notes say what moved.

## Unreleased

- Removed provider-based checkpoint import from decoder-runtime. Use
  AxonMill for checkpoint export or supply Torch Export or ONNX via
  `muxrt import --graph`. The default Cargo build, graph-runtime and
  native-chat retain the `checkpoint-providers` feature.

- Removed the eager `llm.transformers` worker from product composition.
  Its packaging tool and worker now live together in `tests/fixtures/transformers/`
  for sampling and chat regression tests. For native BF16 completion see
  [the decoder bundle](docs/graph-runtime.md#build-a-runnable-decoder-directory).
  It accepts raw prompts. Existing chat packages retain their own worker.

- Added `muxrt stream CATALOG [PLAN] [--reuse]` for resident execution and
  chunked input through the installed native SDK. A single-plan deployment
  can omit its plan ID. The CLI and Rust example share the JSONL adapter.
- Breaking change for graph imports. MuxRT no longer registers private Torch operators.
  Re-export affected archives or run `python -m axonmill.compilers.upgrade_torch old.pt2 new.pt2`
  in AxonMill before importing the new file. Existing native packages and ONNX inputs are unaffected.

### Native SDK

- CUDA workers using `<muxrt/cuda_fixed_pool.hpp>` must add
  `-Isrc/plugins/devices/cuda/native/include` alongside the platform headers.
  The platform no longer forwards includes into the CUDA plugin.

### Added
- Paired BF16 decode on SM120 can reuse each weight across two independent
  reductions in the full Qwen3-4B plan with all gate/up layers cached.
  This improves agreement with single-request generation. Mixed prefill
  can still change tokens.
- Native CUDA workers can locate cuBLAS 13 under a toolkit or a user
  installation without LD_LIBRARY_PATH. Check available GEMM support
  with `plugins/qk-norm/worker --check-libraries`.
- A native CUDA probe for the Linux archive. The installed CLI and CUDA
  workers read GPU identity, readiness and memory from the driver NVML
  library. Cached chat no longer needs nvidia-smi or shell utilities.
- Optional native Qwen2.5-Omni-3B Thinker and DDPM CIFAR-10 plugins in
  the CUDA archive. The CLI accepts plugin-defined byte attachments.
  Local import supports non-text task names and exact metadata fields.
- Native chat and checkpoint import with removable CUDA plugins, a verified
  default download, and an independent FP64 CPU check. Linux archives now
  contain the native distribution. Python adapters stay in the source tree.
- Native Rust resolution of local executable packages, shared by the SDK and service.
- Independent instance batch selection with optional next-step work limits and shared
  time budgets. Workers that omit work limits can still batch together.
- C++17 page tables and an optional generation runner with a CUDA paged attention example.
- Installed plugin export checks before launch and ownership checks on asynchronous
  worker receipts, including both endpoints of a migration.
- Device plugins that run as separate processes over JSON lines, loaded from
  `MUXRT_DEVICE_PLUGINS`, with device fingerprints for CUDA and Intel NPU.
- Device program cache keyed by fingerprint, builder, source and state spec; background
  program builds that switch in at safe points, with status and journal events.
- Native step program ABI 1 and a CUDA shared-library worker that samples tokens and honours
  stop ids.
- GitHub Actions CI (Rust build and tests, Python test suite on CPU).
- `requirements/` files that declare the Python dependencies of the HTTP gateway and the CUDA
  model workers.
- Contributor guide, security policy and issue and pull request templates.
- A generic Transformers decoder plugin (`src/plugins/llm/transformers`) and
  `tools/prepare_model.py`, which packages a Hugging Face checkpoint for it; see
  `docs/first-chat.md`.
- The Transformers worker reports token usage and the finish reason.
- Chat routes forward sampling fields and stop strings to the worker: `temperature`, `top_p`,
  `seed` and `stop` on the OpenAI route; `temperature`, `top_p`, `top_k` and `stop_sequences`
  on the Anthropic route.
- Tag-triggered Linux x86_64 release archive with a SHA-256 checksum.
- CI lint job: `cargo fmt --check` and `cargo clippy -D warnings`.

### Changed
- The bundled Qwen3 CUDA plugin automatically selects full BF16 reductions
  for eligible new Qwen3-4B imports. The same installation accepts NVFP4
  weights without editing the plugin. Existing imports retain their policy.
- The dense CUDA plugin now handles up to 256 prompt tokens per session per
  step, groups projections, uses Tensor Cores for aligned prompt batches and
  replays one- and two-token CUDA graphs. New reduction orders can affect
  token choices. Re-import checkpoints to select the updated worker.
- Native generation workers may supply a greedy token instead of transferring
  a vocabulary-sized score vector. The full logits path remains available.
- Local package resolution hashes large shards in parallel with up to four
  buffers. Content identity and validation rules are unchanged.
- MuxRT is licensed under the Apache License 2.0.
- The platform layer may not import or link an inference engine; a boundary test enforces it.
- Tests that need a missing toolkit, GPU or header report a skip instead of failing; tests that
  need the model package source checkout (`MUXRT_TEST_MODEL_PACKAGES`) skip without it.
- `python -m tests` prints the full output of each failing module after the summary.
- Product adapter tools are resolved relative to the executable.

### Fixed
- Two timing-dependent test failures under parallel runs: `step_budget` deadlines now allow
  for a cold peer worker start, and `http_boundaries` waits for the asynchronous cancel
  acknowledgement before checking resource owners.

## 0.1.0 - 2026-11-26

First tagged snapshot: the Rust scheduler and SDK, the shared local service, Python worker
runtime, CUDA and Intel NPU device paths, and the HTTP gateway.
