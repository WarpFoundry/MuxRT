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

### Hyperflare vs MuxRT

**Qwen3.5 · RTX 5060 Ti (16 GiB) · 24 December 2026.** We compared MuxRT 0.2.0 with Hyperflare 0.7.8 using the same weights, tokenizer and input IDs. Both used BF16 weights and KV cache, a 1,024-token context and one greedy request at a time. Pruning, speculative decoding and prefix reuse were off.

Each model lists Hyperflare first, followed by MuxRT running AxonMill artifacts. With 512 input tokens, time to first token (TTFT) includes prefill and service overhead. Decode covers the next 15 tokens. Ranges span four round medians. Savings and gains use matched rounds. Accuracy covers 384 MMLU-Pro holdout questions.

| Model | Engine | TTFT (ms) ↓ | Saved (ms) | Decode (tok/s) ↑ | Gain | Accuracy ↑ |
|---|---|---:|---:|---:|---:|---:|
| 0.8B | Hyperflare | 16.83–17.25 | — | 238.9–239.4 | — | 27.9% |
| 0.8B | MuxRT | 16.19–16.52 | +0.59–0.85 | 261.9–262.5 | +9.5–9.8% | 29.2% |
| 2B | Hyperflare | 36.67–37.11 | — | 104.5 | — | 36.7% |
| 2B | MuxRT | 36.32–36.57 | +0.35–0.64 | 132.3–132.4 | +26.6–26.7% | 37.5% |
| 4B | Hyperflare | 84.74–85.57 | — | 48.0 | — | 52.1% |
| 4B | MuxRT | 82.99–84.99 | -0.19 … +1.97 | 54.4–54.6 | +13.5–13.8% | 52.3% |
| [4B retest](replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/) | Hyperflare | 84.51–85.30 | — | 48.0 | — | 52.1% |
| [4B retest](replays/evidence/graph-checkpoint/hyperflare-bf16/admission-4b-73bcd188/) | MuxRT | 82.51–83.47 | +1.17–2.52 | 54.5–54.6 | +13.5–13.8% | 52.3% |

The first three pairs use MuxRT `5ea78f6a`. The 4B retest with MuxRT `73bcd188` and AxonMill `de6a135` passed 24/24 holdout latency checks. Both imports answered 201/384 correctly, including all 200 that Hyperflare got right. Both missed question 531, which the original BF16 model answered correctly. On development, MuxRT passed 24/24 latency checks and missed three previously correct answers, one against Hyperflare and two against the original model.

**Release checks remain open.** Across the three original runs, MuxRT passed 143/144 latency checks but missed two answers Hyperflare got right. Including the original BF16 model and MuxRT controls brings the total to nine distinct misses.

<details>
<summary>Installed MuxRT 73bcd188 · Device prefill and worker memory</summary>

| Model | 16 tokens (ms) | 128 tokens (ms) | 512 tokens (ms) | Sampled peak (MiB) |
|---|---:|---:|---:|---:|
| 0.8B | 4.24 | 5.44 | 15.03 | 1,520 |
| 2B | 9.69 | 11.32 | 35.26 | 5,552 |
| 4B | 23.00–23.01 | 27.73–27.75 | 81.93–82.00 | 13,170 |

[Six runs](replays/evidence/graph-checkpoint/hyperflare-bf16/device-73bcd188/) with AxonMill de6a135. Device times span Torch Export and ONNX medians and exclude service overhead. Memory was sampled every 10 ms in a separate pass and may miss short peaks.

</details>

<details>
<summary>5ea78f6a · Answer retention and timings for 16, 128 and 512 input tokens</summary>

Each column shows **development / holdout**. Each set contains 384 MMLU-Pro questions. The development set informed policy selection. The holdout excluded 2,944 previously used IDs. A loss counts a question MuxRT with AxonMill missed that a reference answered correctly in at least one run. The last column counts each question once across Hyperflare, the original BF16 model and MuxRT controls.

| Model | Hyperflare correct | MuxRT correct | Latency checks passed | Lost vs Hyperflare | Lost vs any reference |
|---|---:|---:|---:|---:|---:|
| 0.8B | 106 / 107 | 109 / 112 | 24/24 · 24/24 | 0 / 0 | 0 / 0 |
| 2B | 131–132 / 141 | 136 / 144 | 24/24 · 24/24 | 0 / 1 | 0 / 5 |
| 4B | 189 / 200 | 190 / 201 | 24/24 · 23/24 | 1 / 0 | 3 / 1 |

MuxRT missed question 11074 on the 2B holdout and 11095 on the 4B development set. Hyperflare changed its answer on 4832 when the order changed on 2B. The 4B holdout also missed one first-token target by 0.19 ms.

The original BF16 models scored 103, 133 and 189 on development, in order of increasing size. Both AxonMill imports retained all original correct answers on 0.8B and 2B. On 4B they lost 2479 and 11059. The table below covers the holdout, where 4B matched the original total but lost 531 and gained 7422.

| Model | Original BF16 | MuxRT direct | MuxRT with AxonMill | Original answers lost with AxonMill |
|---|---:|---:|---:|---:|
| 0.8B | 111 | 112 | 112 | 0 |
| 2B | 148 | 144 | 144 | 5 |
| 4B | 201 | 200 | 201 | 1 |

| Model | Input tokens | Hyperflare TTFT (ms) | MuxRT TTFT (ms) | Hyperflare next 15 (ms) | MuxRT next 15 (ms) |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 9.76–10.06 | 4.79–5.34 | 62.41–62.53 | 55.37–55.56 |
| 0.8B | 128 | 10.29–10.51 | 6.27–6.66 | 62.46–62.66 | 55.67–55.77 |
| 0.8B | 512 | 16.83–17.25 | 16.19–16.52 | 62.64–62.79 | 57.15–57.26 |
| 2B | 16 | 20.28–20.49 | 10.14–10.44 | 143.14–143.25 | 112.40–112.48 |
| 2B | 128 | 20.62–20.85 | 11.89–12.16 | 143.26–143.34 | 112.56–112.67 |
| 2B | 512 | 36.67–37.11 | 36.32–36.57 | 143.50–143.56 | 113.31–113.41 |
| 4B | 16 | 44.78–44.89 | 23.37–23.91 | 311.98–312.07 | 271.54–272.44 |
| 4B | 128 | 45.49–45.77 | 28.14–28.66 | 312.13–312.17 | 272.07–272.42 |
| 4B | 512 | 84.74–85.57 | 82.99–84.99 | 312.60–312.76 | 274.76–275.57 |

Each check compares median latency for one import (Torch Export or ONNX), round, input length and phase. Two rounds give 24 checks per model. Each median uses eight requests after two warmups. We computed gains within each matched round before rounding.

For 0.8B we alternated requests with optional MuxRT layer views disabled. Sampled peak memory was 1,658 MiB for Hyperflare and 1,520 MiB for MuxRT. For 2B and 4B we alternated entire processes on the same GPU with layer views enabled. AxonMill used graph rounding with the `matrix` and `mixer-matrix` prefill policies respectively. [Measurements and replay](replays/evidence/graph-checkpoint/hyperflare-bf16/fresh-panels-5ea78f6a/)

</details>

### vLLM and SGLang vs MuxRT · 22 December 2026

**External engine / MuxRT** in each pair. The [earlier decoder build](replays/evidence/graph-checkpoint/decoder-runtime-suite/) used AxonMill 177379b, a 640-token context and one greedy request on the same RTX 5060 Ti. Both engines used BF16 weights and KV with pruning, speculation and prefix reuse off. Timings cover 512 input tokens and the next 15 tokens. Peak GPU memory was sampled. Losses count answers only the external engine got right.

| Model | External engine | TTFT (ms) ↓ | Decode (tok/s) ↑ | Peak MiB ↓ | Correct / 384 ↑ | Losses ↓ |
|---|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 6.45 / 6.86 | 713.1 / 600.8 | 634 / 546 | 43 / 44 | 0 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 7.25 / 6.93 | 765.4 / 600.7 | 1218 / 546 | 44 / 44 | 1 |
| Qwen3-0.6B | vLLM 0.35.0 | 16.91 / 18.63 | 275.9 / 251.5 | 1762 / 1474 | 87 / 86 | 2 |
| Qwen3-0.6B | SGLang 1.0.0 | 16.38 / 18.59 | 289.1 / 251.9 | 2358 / 1474 | 87 / 86 | 1 |

Across these four comparisons, MuxRT used 13.9–55.2% less peak GPU memory and decoded 8.9–21.5% more slowly. Only SmolLM2 against SGLang had a faster first token at this length. Neither model passed.

<details>
<summary>Earlier builds, default settings and policy experiments</summary>

**MuxRT vs Hyperflare 0.7.8** on one RTX 5060 Ti (16 GiB). Both engines used the same Qwen3.5 weights and input IDs, BF16 weights and KV cache, a 1024-token context, greedy decoding and one request at a time. Pruning, speculative decoding and prefix reuse were off.

**MuxRT decoded faster in all nine cases.** On 4B with 512 input tokens, the first token arrived 1.31–1.71 ms earlier. Answer retention and score repeatability still block release.

**Decode throughput at 512 input tokens** (tokens/s, higher is better). These runs used optional layer views on 2B and 4B. The 0.8B run kept them off.

| Qwen3.5 | Hyperflare 0.7.8 | MuxRT | MuxRT gain |
|---|---:|---:|---:|
| 0.8B | 239.0–239.3 | 263.3–263.7 | +10.2% |
| 2B | 104.5–104.6 | 132.2–132.3 | +26.5% |
| 4B | 47.9 | 54.5 | +13.7% |

Times are in **milliseconds**. Lower is better. First token includes prefill and service overhead. Decode covers the next 15 tokens. Each median uses eight requests after warmup. Ranges span multiple medians. We calculated throughput as 15 divided by median decode time in seconds, comparing each run before rounding.

| Model | Input tokens | MuxRT first | Hyperflare first | MuxRT decode | Hyperflare decode |
|---|---:|---:|---:|---:|---:|
| 0.8B | 16 | 4.85–4.88 | 9.54–9.84 | 55.35–55.39 | 62.44–62.46 |
| 0.8B | 128 | 6.05–6.14 | 9.94–10.12 | 55.61–55.69 | 62.52–62.63 |
| 0.8B | 512 | 15.82–15.94 | 16.64–17.02 | 56.88–56.96 | 62.68–62.75 |
| 2B | 16 | 10.36–10.55 | 20.08–20.63 | 112.36–112.56 | 143.16–143.29 |
| 2B | 128 | 12.02–12.19 | 20.67–20.83 | 112.59–112.78 | 143.32–143.37 |
| 2B | 512 | 36.15–36.41 | 36.86–37.01 | 113.41–113.48 | 143.43–143.58 |
| 4B | 16 | 23.43–23.44 | 44.62–44.84 | 271.90–272.94 | 312.33–312.34 |
| 4B | 128 | 28.25–28.27 | 45.36–45.41 | 272.28–272.33 | 312.39–312.59 |
| 4B | 512 | 83.12–83.16 | 84.47–84.83 | 275.08–275.35 | 312.98–313.08 |

**Other input lengths.** The table uses lengths divisible by 16. In a separate [128–143 token sweep](replays/evidence/graph-checkpoint/hyperflare-bf16/warp-tiles/), sharing weights across partial rows reduced first-token latency at 143 tokens by 24.1% on 0.8B, 29.5% on 2B and 30.3% on 4B compared with the previous MuxRT worker. On 4B that took latency from 102.53–102.68 to 71.54–71.56 ms. At 128 tokens the same build was slightly slower on 4B.

On 4B, the [optional matrix-tail plan](replays/evidence/graph-checkpoint/hyperflare-bf16/whole-prefill/) reduced first-token latency at 143 tokens from **71.40–72.01 to 38.97–39.13 ms** compared with the MuxRT default. At 128 tokens it was 1.5% slower on average. The plans chose different first tokens on 2 of 160 prompts. The Hyperflare comparison above uses the default 4B plan.

**Correct answers out of 384 and sampled GPU memory.** The panel was used for plan selection. “Lost” counts answers Hyperflare got right and MuxRT missed. A dash means no comparable memory sample was recorded.

| Model | MuxRT correct | Hyperflare correct | Lost | MuxRT MiB | Hyperflare MiB |
|---|---:|---:|---:|---:|---:|
| 0.8B | 109 | 106 | 0 | 1,648 | 1,658 |
| 2B | 131 | 130 | 2 | 5,776 | 3,814 |
| 4B | 185 | 188 | 3 | 13,490 | — |

With optional layer views off, the [0.8B installation test](replays/evidence/graph-checkpoint/hyperflare-bf16/installed-5ea78f6a/) measured **1,520 MiB for MuxRT and 1,658 MiB for Hyperflare**. MuxRT retained all 109 required answers and passed 24 latency checks. Hyperflare log probabilities varied on one question.

A [separate 0.8B development build](replays/evidence/graph-checkpoint/hyperflare-bf16/process-alternation/) used optional layer views. With alternating requests and 512 input tokens, MuxRT generated the next 15 tokens in **50.13–50.30 ms** versus **62.74–62.79 ms** for Hyperflare. Sampled peaks were **2,256 and 1,658 MiB**, respectively. Hyperflare scores varied on two questions even with scheduler cost caching disabled.

**The new 2B policy scored 136/384 and retained every correct answer from both Hyperflare runs and the MuxRT default.** The 4B policy scored 190/384 but missed one Hyperflare answer. Some Hyperflare log probabilities varied between passes, so release qualification remains open.

<details>
<summary>24 December review · Qwen3.5 prefill policies vs Hyperflare</summary>

The [24 December 2026 measurements](replays/evidence/graph-checkpoint/hyperflare-bf16/block-policies/) used the same RTX 5060 Ti, weights and inputs, BF16 weights and KV cache, and single-session greedy decoding. AxonMill fixed one policy per checkpoint for the same MuxRT worker. Hyperflare 0.7.8 timings came from a separate archived run on that GPU.

| Size | Engine and policy | First token (ms) | Next 15 (ms) | Correct / 384 | Misses (reference / all runs) | Latency checks passed |
|---|---|---:|---:|---:|---:|---:|
| 2B | Hyperflare | 36.61–37.12 | 143.48–143.54 | 130 | — | — |
| 2B | MuxRT · scalar | 36.88–36.89 | 113.47–113.52 | 131 | 2 / 3 | 11/12 |
| 2B | MuxRT · matrix | 36.07–36.78 | 113.31–113.32 | 130 | 2 / 4 | 11/12 |
| 2B | MuxRT · delta-matrix | 36.33–36.60 | 113.29–113.46 | 132 | 2 / 3 | 12/12 |
| 2B | MuxRT · gqa-matrix | 36.21–36.23 | 113.28–113.31 | 133 | 1 / 2 | 12/12 |
| 2B | MuxRT · ffn-matrix | 36.07–36.19 | 113.29–113.38 | 136 | 0 / 1 | 24/24 |
| 2B | MuxRT · matrix + graph | 36.10–36.88 | 113.28–113.37 | 136 | 0 / 0 | 24/24 |
| 4B | Hyperflare | 84.47–84.83 | 312.98–313.08 | 188 | — | — |
| 4B | MuxRT · scalar | 83.53–84.06 | 275.46–275.49 | 185 | 3 / 4 | 12/12 |
| 4B | MuxRT · matrix | 83.22–84.00 | 274.82–275.14 | 189 | 1 / 2 | 12/12 |
| 4B | MuxRT · delta-matrix | 83.02–83.91 | 274.75–275.47 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · gqa-matrix | 83.05–83.27 | 274.80–276.58 | 188 | 2 / 3 | 12/12 |
| 4B | MuxRT · mixer-matrix | 83.16–83.96 | 274.75–275.05 | 189 | 1 / 1 | 24/24 |
| 4B | MuxRT · mixer-matrix + graph | 83.03–83.85 | 274.78–275.92 | 190 | 1 / 1 | 24/24 |

The [stage comparison](replays/evidence/graph-checkpoint/hyperflare-bf16/stage-tails/) used matrix tails only in the feed-forward network on 2B and only in the attention and recurrent projections on 4B. Each stage-specific row combines 24 checks across Torch Export and ONNX against the same archived Hyperflare reference.

On 2B, graph rounding with matrix tails only in the feed-forward network reduced the score from 136 to 130. Using [matrix tails and graph rounding at every stage](replays/evidence/graph-checkpoint/hyperflare-bf16/rounding-pairs/) restored the score to 136. Torch Export and ONNX gave identical outputs and each passed 12 latency checks.

Latency ranges cover two round medians at 512 input tokens, each with two warmups and eight measured requests. Each check requires matching or beating the reference for one length (16, 128 or 512), phase and round. The delta-matrix ranges include Torch Export and ONNX, each passing 12 checks. Misses count correct Hyperflare answers that MuxRT lost, first against the rebuilt reference, then across both reference builds combined. The 384 questions informed policy selection.

</details>

**MuxRT memory update.** In a separate [before-and-after test](replays/evidence/graph-checkpoint/hyperflare-bf16/tied-allocation/) with optional layer views disabled, allocating only the space needed for the lossless vocabulary encoding reduced sampled peak GPU memory from **1,648 to 1,520 MiB** (0.8B), **3,792 to 3,568 MiB** (2B) and **8,338 to 8,018 MiB** (4B). All 90 responses matched byte for byte. Hyperflare was not rerun for this test.

<details>
<summary>Lower memory budgets at 512 input tokens</summary>

In a [separate MuxRT test](replays/evidence/graph-checkpoint/hyperflare-bf16/view-credit/), we enabled the first optional layout on each model. The Hyperflare column repeats the archived reference above. At this budget 4B took about 17 ms longer to decode 15 tokens than Hyperflare. All 360 timing responses matched the previous MuxRT worker in token IDs and log probabilities.

| Qwen3.5 | MuxRT peak (MiB) | MuxRT first (ms) | MuxRT decode (ms) | Hyperflare decode (ms) |
|---|---:|---:|---:|---:|
| 0.8B | 1,616 | 15.78–16.53 | 56.10–56.20 | 62.68–62.75 |
| 2B | 3,728 | 36.01–36.61 | 132.63–132.76 | 143.43–143.58 |
| 4B | 8,210 | 83.17–83.34 | 330.02–330.17 | 312.98–313.08 |

</details>

- **0.8B** uses the [installed 0efcfcf2 candidate](replays/evidence/graph-checkpoint/hyperflare-bf16/installed-0efcfcf2/). Each AxonMill import ran against a fresh Hyperflare process with alternating requests and optional layer views disabled. All 24 latency comparisons passed. Hyperflare chose the same answers but returned different log probabilities on one question, failing the strict repeatability check. A [seven-run follow-up](replays/evidence/graph-checkpoint/hyperflare-bf16/scheduler-policies/) reproduced peer score changes under all three scheduler policies. MuxRT retained every correct peer answer in all seven runs.
- **0.8B repeatability.** In a [separate four-run comparison](replays/evidence/graph-checkpoint/hyperflare-bf16/checkpoint-budget/), MuxRT scored 109/384 against 106/384 and passed 48/48 latency checks. With extra scheduler checkpoint work disabled, Hyperflare scores still changed in two of the four paired runs.
- **Import consistency** was checked separately. For all three sizes, direct loading, Torch Export and ONNX produced byte-identical responses across 848 requests per path. This includes the missed answers below.
- **2B** uses [alternating requests](replays/evidence/graph-checkpoint/hyperflare-bf16/paired-2b/) for both Torch Export and ONNX. The tables show default settings. Disabling optional layer views reduced sampled memory from 5,776 to **3,792 MiB** against 3,814 MiB for Hyperflare. The decode gain at 512 tokens fell to **6.8%**. Both configurations passed 24/24 latency checks and lost the same two answers. With views disabled, Hyperflare scores varied on one question.
- **4B** uses [separate runs on the same GPU](replays/evidence/graph-checkpoint/hyperflare-bf16/staged-residual/). Two BF16 copies exceed available memory. Direct loading passed 12/12 latency checks against archived Hyperflare timings. The MuxRT memory reading comes from an earlier build. Across current and historical reference runs, MuxRT missed three distinct correct answers on 2B and four on 4B.

[Measurements and test configuration](docs/benchmarks.md)

</details>

## License

Apache-2.0.
