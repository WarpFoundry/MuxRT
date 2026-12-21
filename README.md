# MuxRT

MuxRT is a modular inference runtime for Linux PCs that run several models on the same
hardware. A Rust scheduler decides when each model may run and reserves memory for it.
Each model runs in its own worker process.

With decoder-runtime and decoder-builder installed, use
`bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" decoder` to [build a runnable
decoder directory](docs/graph-runtime.md#build-a-runnable-decoder-directory).

The optional [offline graph builder](builders/graph/README.md) adds
`muxrt import --graph` for supported BF16 Torch exports and ONNX graphs.
For a local supported checkpoint, use the smaller decoder builder and
[build a paired decoder](docs/graph-runtime.md#build-a-paired-bf16-decoder-from-a-local-checkpoint).
With decoder-runtime and [text assets](docs/graph-runtime.md#generate-text-without-python),
run `bin/muxrt generate decoder "The capital of France is" 12`.
Deployment uses the native host and generated package without Python.

**Current milestone — BF16 autoregressive inference on one CUDA GPU.**
AxonMill selects a plan offline for the two exports of one checkpoint.
MuxRT owns scheduling, KV state and incremental generation. The
[release check](replays/evidence/graph-checkpoint/bounded-prefill/) requires
no accuracy loss and parity or better against both vLLM and SGLang for
first-token latency and decode at every tested length in both launch orders.

**Release status (2026-12-22) — BF16 preview.** Both graph imports produced
identical answers for each checkpoint. Peak memory was below both peers.
SmolLM2 selected a calibrated replay plan with bounded prefill storage
from ten candidates. Qwen3 retained the preview plan from six candidates.
First-token latency cleared 9 of 12 comparisons and decode cleared 2 of 12, both on
SmolLM2 against vLLM at 16 and 128 tokens. Some first-token and answer checks also failed.
The next priority is to reduce single-request decode latency across both
graphs and repeat the external checks with the same runtime build.
FP4 follows BF16 qualification. Diffusion work is on hold.

The first release supports multiple models on **one NVIDIA CUDA GPU**. The device plugin
interfaces leave room for future Ascend and AMD GPU backends. Neither backend is implemented.

Native model implementations are separately removable plugins. A model package supplies code, weights, operators
and device requirements. Applications drive a model through the Rust SDK, or share one
scheduler through a local service with native, OpenAI-compatible and Anthropic-compatible
HTTP routes in the optional source gateway.

> **Status: 0.x preview.** Until 1.0, the catalog and manifest formats, the socket and
> HTTP routes, the Rust SDK and the native step ABI may change between minor releases.
> Breaking changes are listed in [CHANGELOG.md](CHANGELOG.md).

[Joint release checks](docs/acceptance.md#同一安装包的多任务验收) cover the installed Torch and ONNX
importers, optional offline planning, native deployment and matched engine
comparisons. Equal performance qualifies when quality and memory checks pass.
The current preview has not passed all release checks.

## Requirements and hardware

| Component | Requirement |
|---|---|
| OS | Linux x86_64 |
| Build | Rust 1.88 or newer, Cargo, a C++17 compiler for native model operators |
| Native CUDA SDK and service | NVIDIA driver, device tools and the libraries required by the prepared executable |
| Source-only CPU example | Python 3 standard library (3.12 is tested) |
| Source-only HTTP gateway, test suite | `pip install -r requirements/service.txt` |
| Source-only Python CUDA workers | `pip install -r requirements/cuda.txt` (PyTorch 2.8, CUDA 12.8 driver) |

| Device | State | Verified on |
|---|---|---|
| NVIDIA CUDA GPU | Supported; BF16 language, embedding, speech and diffusion models | RTX 5060 Ti 16 GB (sm_120) |
| Intel NPU | Experimental only, outside the first release | Core Ultra 7 265K |
| CPU | Example and test path only | — |

The `muxrt` crate registers CUDA by default. Build with
`cargo build --locked -p muxrt --features intel-npu` to include the experimental Intel
provider. This flag controls the Rust product only. Python tools use their own plugin
composition. A workspace build also builds the individual plugin crates.

The CUDA archive targets compute capability 8.0 and newer. Only the GPU above has been measured. See [results](docs/acceptance.md).

On a 16 GiB RTX 5060 Ti, the shared service ran three unmodified BF16
checkpoints through two plugin profiles. In separate, single-model tests,
MuxRT finished an on-demand session of 16 requests faster than vLLM 0.35.0
on all three checkpoints. vLLM had higher resident throughput on each.
See the [per-model measurements](replays/evidence/native-multi/README.md)
and [two-model walkthrough](docs/first-chat.md#run-two-checkpoints-on-one-gpu).

The native archive also supports
[Qwen2.5-Omni-3B image and audio questions](docs/first-chat.md#ask-about-an-image-or-audio),
[English Whisper-tiny transcription](docs/first-chat.md#transcribe-a-short-english-recording),
[Stable Diffusion 1.5 text-to-image](docs/first-chat.md#generate-a-512--512-png-from-text)
and [unconditional DDPM image generation](docs/first-chat.md#generate-an-unconditional-32--32-image).
Supply the corresponding checkpoint directories. FFmpeg enables common media
formats. The runtime requires neither Python nor PyTorch.
See the [paired measurements and limitations](replays/evidence/native-comparison/README.md).

## Native execution

The SDK can drive one compiled model without the shared scheduler. Build it with
`cargo build --locked -p muxrt --no-default-features --lib`. Build the shared service
with `cargo build --locked -p muxrt --release --bin muxrt`. Both paths accept
[local native releases](docs/cloud-releases.md#local-native-executables) without a
Python interpreter. Python workers and the HTTP gateway have separate dependencies.

The service chooses a ready instance and reserves its first request. The
[instance selector](src/platform/crates/instance-batch) proposes compatible rows using
the worker’s next-step work limits. Machine control admits a prefix within time and
memory budgets. The [native generation example](src/products/muxrt/examples/native_generation)
uses chunked prefill, logical cache pages and a CUDA attention kernel. Other model
families can expose their own units or use a single forward call.

## Quick start

On Linux x86-64 with a compatible NVIDIA driver and its NVML library, verify the Linux archive,
extract it, and keep the two directories `bin/` and `plugins/` together.
The first request downloads the official BF16 checkpoint through curl and
checks its hashes. Subsequent requests work offline.

```sh
sha256sum -c muxrt-VERSION-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-VERSION-linux-x86_64.tar.gz
cd muxrt-VERSION-linux-x86_64
bin/muxrt chat @default 'What is the capital of France?' 16
```

To build the archive from source with Rust 1.88+, a CUDA toolkit (tested
with 13), jq, a C++17 compiler and nlohmann-json headers, run the following
from the checkout. Set `CUDA_HOME` if the toolkit is outside /usr/local/cuda.

```sh
.github/scripts/package-release.sh local
.github/scripts/smoke-release.sh local
```

The build writes the archive and checksum under `dist/`. The source smoke
test needs jq. The optional `native-chat` feature keeps tokenizer dependencies
out of the standalone SDK. [Offline use and shared service](docs/first-chat.md)
· [Plugin interface](extensions/dense-cuda/README.md) · [Deployment](docs/deployment.md)
· [SDK and optional HTTP adapters](docs/interfaces.md).

## Layout

All core code lives under `src/`, split by layer. Dependencies point one way: product → plugins → platform.

```
src/
  platform/   the engine: Rust crates, Python runtime and plugin SDK, native SDK headers
  plugins/    plugin units: devices/, llm/, common/, protocols/
  products/   muxrt/: the shipped composition, crate, binaries, tools and examples
extensions/   separately built native model plugins and validation tools
tests/        automated tests, shared harness and fixtures
replays/      hardware and model replays, benchmarks, recorded evidence
docs/         guides, architecture and records
```

[docs/repository-layout.md](docs/repository-layout.md) says what belongs in each layer and
how the boundaries are enforced.

## Testing

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements/service.txt
cargo test --workspace --locked                  # Rust unit and integration tests
cargo build --workspace --all-targets --locked   # host binary and SDK examples
.venv/bin/python -m tests -j 8                   # every automated Python module
.venv/bin/python -m unittest tests.boundaries.layers   # layer boundary check alone
```

`python -m tests` runs each module in its own interpreter and reports modules that need an
absent optional dependency (torch, onnxruntime, a system header) as skipped; pass
`--strict` to fail on skips, or substrings to filter. Modules drive the debug build; `--profile
release` drives a `cargo build --release --workspace --all-targets` instead. Trials that need a GPU, NPU or
downloaded checkpoints live in [replays/](replays/README.md) and run by hand.

## Documentation

[docs/README.md](docs/README.md) indexes every document: guides, architecture, the
requirements baseline and the measurement records.

## Security and contributing

Model packages, catalog adapters and device plugins run code with your user's
permissions, and the local socket and HTTP gateway have no authentication. Read
[SECURITY.md](SECURITY.md) before serving untrusted packages or exposing a port, and report
vulnerabilities privately as described there. [CONTRIBUTING.md](CONTRIBUTING.md) covers the
layer rules, build steps and commit conventions.

## License

MuxRT is licensed under the [Apache License 2.0](LICENSE).
