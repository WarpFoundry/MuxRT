# MuxRT

[![CI](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20CUDA-087f8c)

[WarpFoundry](https://github.com/WarpFoundry) · [Getting started](docs/getting-started.md) · [Architecture](docs/architecture.md) · [Models](docs/supported-models.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](CONTRIBUTING.md)

[Quick start](#quick-start) · [Documentation](docs/README.md) · [Measurements](replays/README.md) · [Changelog](CHANGELOG.md)

MuxRT is a native inference engine for on-device BF16 text generation on one NVIDIA GPU. The Rust host schedules requests and manages resources. Native CUDA workers execute models and maintain session state. You can load a local checkpoint directly or use [AxonMill](https://github.com/WarpFoundry/AxonMill) to prepare it offline. MuxRT runs without Python.

## Supported models

The [support matrix](docs/graph-runtime.md#supported-models) lists the tested checkpoints and the verification level for each. Direct loading covers Qwen3.5, Qwen3, SmolLM2 Instruct and Llama 3.2 Instruct. Only the text component of multimodal checkpoints is supported.

## Local benchmarks

On an RTX 5060 Ti, [Qwen3.5-0.8B](replays/evidence/graph-checkpoint/hyperflare-bf16/fused-release/) passed all 24 first-token and decode comparisons against a matched BF16 configuration of Hyperflare 0.7.8. MuxRT retained all 109 required answers on a 384-question panel used to select execution plans. These results measure that panel only.

[Separate runs with Qwen3.5-2B and 4B](replays/evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) fell short of the same quality and latency targets. MuxRT missed two reference answers on 2B and four on 4B. The two engines ran sequentially to fit the larger model on one card.

## Quick start

On Linux x86_64, use a single NVIDIA GPU with a compatible driver. From the
directory containing the runtime archive and its checksum, run

```sh
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "What is the capital of France?" 16
```

Download the [original checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B)
separately. Keep the configuration, tokenizer, weight shards and index together.
Set `MUXRT_CACHE` to a private directory with room for a copy of the weights.
To build the archive from source, see [Development](#develop).

## Generate text

For a prepared decoder directory containing the runtime, tokenizer, deployment descriptor and package, run

```sh
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

For Torch Export and ONNX inputs, prepare the directory with [AxonMill](https://github.com/WarpFoundry/AxonMill) on a build machine. The runtime and the native CUDA worker are distributed separately from the offline frontends. See [deployment](docs/graph-runtime.md).

## Develop

Use Linux x86_64, Rust 1.88 or newer, a C++17 compiler and nlohmann JSON headers. Building CUDA artifacts also requires the CUDA toolkit. The project includes a native test process that exercises real host and SDK transports.

```sh
.github/scripts/check-native.sh
cargo test --workspace --locked
cargo build --locked --release -p muxrt --bin muxrt --no-default-features --features scheduler,decoder-chat
```

To create the runtime archive under `dist/`, run `sh .github/scripts/package-release.sh 0.2.0 --decoder-only` on a CUDA build machine. Use a clean checkout so the archive matches the source revision.

The [product](src/products/muxrt) uses [platform crates](src/platform/crates) and [native plugins](src/plugins). See the [documentation index](docs/README.md), [requirements](docs/requirements.md), [development plan](docs/development-plan.md), [validation log](docs/acceptance.md), [security policy](SECURITY.md) and [Apache 2.0 license](LICENSE).
