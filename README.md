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

**MuxRT vs Hyperflare 0.7.8** on one RTX 5060 Ti (16 GiB). Both engines used the same Qwen3.5 weights and input IDs, BF16 weights and KV cache, a 1024-token context, greedy decoding and one request at a time. Pruning, speculative decoding and prefix reuse were off.

**MuxRT decoded faster in all nine cases.** With 512 input tokens, decode throughput was about **10.2% higher on 0.8B**, **26.6% higher on 2B** and **13.7% higher on 4B**. The first token arrived 1.31–1.71 ms earlier on 4B at that length. Answer retention and score repeatability still block release.

Times are in **milliseconds**. Lower is better. First token includes prefill and service overhead. Decode covers the next 15 tokens. Each median uses eight requests after warmup. Ranges span multiple medians. We calculated throughput as 15 divided by median decode time in seconds, comparing each run before rounding.

| Model | Input tokens | MuxRT first | Hyperflare first | MuxRT decode | Hyperflare decode |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 4.85–4.88 | 9.54–9.84 | 55.35–55.39 | 62.44–62.46 |
| 0.8B | 128 | 6.05–6.14 | 9.94–10.12 | 55.61–55.69 | 62.52–62.63 |
| 0.8B | 512 | 15.82–15.94 | 16.64–17.02 | 56.88–56.96 | 62.68–62.75 |
| 2B | 16 | 10.16–10.25 | 20.19–20.35 | 112.48–112.52 | 143.20–143.27 |
| 2B | 128 | 11.87–11.95 | 20.43–20.82 | 112.53–112.60 | 143.33 |
| 2B | 512 | 36.12–36.21 | 36.61–37.12 | 113.33–113.37 | 143.48–143.54 |
| 4B | 16 | 23.43–23.44 | 44.62–44.84 | 271.90–272.94 | 312.33–312.34 |
| 4B | 128 | 28.25–28.27 | 45.36–45.41 | 272.28–272.33 | 312.39–312.59 |
| 4B | 512 | 83.12–83.16 | 84.47–84.83 | 275.08–275.35 | 312.98–313.08 |

**Partial prefill tiles.** The table above uses lengths divisible by 16. In a separate [128–143 token sweep](replays/evidence/graph-checkpoint/hyperflare-bf16/partial-prefill/), grouping partial rows reduced 4B first-token time at 143 tokens from 254.20–254.21 ms to 104.29–104.39 ms compared with the previous MuxRT worker. The 128-token case still took about 30 ms.

**Correct answers out of 384 and sampled GPU memory.** The panel was used for plan selection. “Lost” counts answers Hyperflare got right and MuxRT missed. A dash means no comparable memory sample was recorded.

| Model | MuxRT correct | Hyperflare correct | Lost | MuxRT MiB | Hyperflare MiB |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 106 | 0 | 1,648 | 1,658 |
| 2B | 131 | 130 | 2 | 5,776 | — |
| 4B | 185 | 188 | 3 | 13,490 | — |

- **0.8B** uses the [installed 0efcfcf2 candidate](replays/evidence/graph-checkpoint/hyperflare-bf16/installed-0efcfcf2/). Each AxonMill import ran against a fresh Hyperflare process with alternating requests and optional layer views disabled. All 24 latency comparisons passed. Hyperflare chose the same answers but returned different log probabilities on one question, failing the strict repeatability check.
- **Import consistency** was checked separately. For all three sizes, direct loading, Torch Export and ONNX produced byte-identical responses across 848 requests per path. This includes the missed answers below.
- **2B and 4B** used direct imports and separate runs on the same GPU. With the [updated MuxRT worker](replays/evidence/graph-checkpoint/hyperflare-bf16/staged-residual/), both sizes passed all 12 latency checks against saved measurements from the rebuilt Hyperflare deployments. The rebuilt peer changed 11 choices on 2B and one on 4B despite identical weight files. Across both peer builds, MuxRT missed three distinct correct answers on 2B and four on 4B. Memory samples come from the earlier full-view build.

[Measurements and test configuration](replays/evidence/graph-checkpoint/hyperflare-bf16/tied-rows/)

## License

Apache-2.0.
