# MuxRT

**English** · [简体中文](README.zh-CN.md)

[![CI](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/WarpFoundry/MuxRT/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE)
![Platform](https://img.shields.io/badge/platform-Linux%20x86__64%20%7C%20CUDA-087f8c)

**Run local language models on one NVIDIA GPU without Python.** Load a BF16 SafeTensors directory, ask a question and stream tokens from a native CUDA worker. A Rust host schedules requests, manages GPU memory and keeps sessions isolated.

![Local weights or an AxonMill checkpoint enter the Rust host, which schedules work on a CUDA GPU.](docs/pipeline.svg)

[Documentation](docs/README.md) · [Measurements](docs/measurements.md) · [AxonMill](https://github.com/WarpFoundry/AxonMill)

> **Developer preview** · The BF16 text path is available from source. Per-question accuracy checks remain open.

## Quick start

From the repository root on Linux x86_64, use Rust 1.88+, a C++17 compiler, nlohmann JSON headers and the CUDA toolkit. Put the original Qwen3.5-0.8B checkpoint under `$HOME/models`.

```sh
sh .github/scripts/package-release.sh 0.2.0 --decoder-only
cd dist
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "What is the capital of France?" 16
```

Already have an archive? Start at the checksum step in its directory. Keep the tokenizer, configuration, index and weights together. [First chat and troubleshooting](docs/getting-started.md)

## Supported models

| Family | Tested direct loads | Verified AxonMill export |
|---|---|---|
| Qwen3.5 | 0.8B, 2B, 4B | All three |
| Qwen3 | 0.6B, 4B | Unverified |
| SmolLM2 Instruct | 135M, 1.7B | Unverified |
| Llama 3.2 Instruct | 1B, 3B | Unverified |

For direct loading, skip the compiler. Use AxonMill when you want to check both graph frontends before deploying. Only text generation is covered.

## Local benchmarks

**Hyperflare 0.7.8 → MuxRT 0.2.0 with AxonMill checkpoints** · RTX 5060 Ti 16 GiB, 512 input tokens, BF16 weights and KV cache. We used a local Hyperflare recipe to match KV precision. Both engines used the same weights and input IDs, one greedy request at a time, with pruning, speculation and prefix reuse off.

| Qwen3.5 | First token (ms) ↓ | Decode (tok/s) ↑ | Decode gain | Accuracy ↑ |
|---|---:|---:|---:|---:|
| 0.8B | 16.83–17.25 → 16.19–16.52 | 238.9–239.4 → 261.9–262.5 | **+9.5–9.8%** | 27.9% → 29.2% |
| 2B | 36.67–37.11 → 36.32–36.57 | 104.5 → 132.3–132.4 | **+26.6–26.7%** | 36.7% → 37.5% |
| 4B | 84.51–85.30 → 82.51–83.47 | 48.0 → 54.5–54.6 | **+13.5–13.8%** | 52.1% → 52.3% |

Ranges cover four round medians. Decode covers the next 15 tokens. Accuracy uses 384 MMLU-Pro holdout questions. The 0.8B and 2B runs used MuxRT `5ea78f6a`. The 4B retest used `73bcd188`. Total scores rose, but 2B and 4B still missed answers the references got right. Hyperflare scores also varied between runs.

## Get involved

Tried a different GPU? Share the card, driver, model and first-token latency. See the [contribution guide](docs/development.md#contributing). Star this repository to bookmark it, or use **Watch → Custom → Releases** for version updates.

## License

Apache-2.0.
