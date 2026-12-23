# MuxRT

**English** · [简体中文](README.zh-CN.md)

[![CI](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20CUDA-087f8c)

[Documentation](docs/README.md) · [Benchmarks](docs/benchmarks.md) · [Contributing](docs/development.md#contributing)

MuxRT is a lightweight inference engine for on-device BF16 text generation on one NVIDIA GPU. It runs without Python.

- Load local SafeTensors weights directly or prepare a checkpoint offline with [AxonMill](https://github.com/WarpFoundry/AxonMill).
- Schedule requests and manage GPU resources with a Rust host.
- Run prefill and decode with native CUDA workers that maintain session state.

## Quick start

Use Linux x86_64 with a compatible NVIDIA driver. Download the original Qwen3.5-0.8B checkpoint separately. Keep the configuration, tokenizer, weight shards and index together. From the directory containing the runtime archive and checksum, run

```sh
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "What is the capital of France?" 16
```

Set `MUXRT_CACHE` to a private directory with room for a copy of the weights. See Documentation for source builds.

### Generate text

For a prepared deployment with its own runtime, run

```sh
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

## Supported models

| Family | Tested direct loads | Verified AxonMill export |
|---|---|---|
| Qwen3.5 | 0.8B, 2B, 4B | All three |
| Qwen3 | 0.6B, 4B | Unverified |
| SmolLM2 Instruct | 135M, 1.7B | Unverified |
| Llama 3.2 Instruct | 1B, 3B | Unverified |

Only the text component of multimodal models is supported.

## Local benchmarks

On an RTX 5060 Ti, Qwen3.5-0.8B passed all 24 latency checks against Hyperflare 0.7.8 and retained all 109 required answers on a 384-question panel used for plan selection. Separate runs on 2B and 4B missed latency targets and lost two and four reference answers respectively.

## License

Apache-2.0.
