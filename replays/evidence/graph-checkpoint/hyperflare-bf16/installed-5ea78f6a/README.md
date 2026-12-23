# Installation test on 24 December 2026

The [verdict](bundle/verdict.json) is **failed**. Hyperflare 0.7.8 returned
log probabilities of −1.581703 and −1.523958 for token 32 on question
4896 with the first import. The second reference process gave the latter
value in both directions. MuxRT returned −1.516687 in every pass.
Both engines repeated their choices. MuxRT scored 109/384, Hyperflare
106/384. All 109 answers required by the source and 93 historical
captures were retained. The panel was used in development.

| 512 token input | MuxRT | Hyperflare |
|---|---:|---:|
| First token (ms) | 16.00–16.37 | 16.83–17.68 |
| Next 15 tokens (ms) | 57.17–57.24 | 62.72–62.80 |
| Sampled process peak (MiB) | 1,520 | 1,658 |

All 24 [service comparisons](bundle/paired/report.json) passed at
16, 128 and 512 input tokens. Ranges span two round medians per graph,
two warmups and eight measurements per length per round. The MuxRT
device prefill medians at 512 were 15.149 and 15.160 ms. Memory was
sampled every 10 ms during separate timing passes with layer views off.
Two fresh reference processes ran with persistent cost caching disabled.
Both engines used BF16 weights and KV, FP32 recurrent state, one greedy
session, context 1024 and no pruning, speculation or prefix reuse.
The [weight audit](bundle/paired/weights.json) matched 1,504,791,232 bytes.

## Installation and replay

We built the standard decoder runtime and builder from a clean archive
of 5ea78f6a using Rust 1.100.1 and a local CUDA 13 toolkit. The local
toolchain differs from the tagged CI workflow. Both archives passed
smoke-decoder.sh with MUXRT_REQUIRE_ALIGNED_PREFILL=1. No worker was
replaced. We generated the frozen fixture and both Qwen3.5-0.8B graph
imports from the AxonMill ef8e873 compiler sources. All eight fixture
input digests matched. The [SDK and service test](bundle/topology/comparison.json)
matched all 88 positions. Direct import, continuation, 1,152 window
checks and 16 fragment cases passed. During [300 cycles](bundle/lifecycle.json)
with Qwen3.5-2B as the second model, sampled worker memory stayed at
2,286 and 5,582 MiB respectively. A temporary path was shortened in resume.log.

Use [check-bundle.sh](../../../../benchmarks/decoder_panel/check-bundle.sh)
with --base-only, --fresh-peer, --checkpoint and --topology. Use
the [history list](bundle/history.sha256) relative to the parent directory.
Run `bash check.sh QUESTIONS_JSON` here to reproduce the stored result.
It prints false and returns 1 after comparing the verdict. A missing
file or invalid capture can cause an earlier exit without a verdict.
