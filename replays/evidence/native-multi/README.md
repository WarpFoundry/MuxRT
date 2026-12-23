# Three checkpoints on one RTX 5060 Ti

2026-12-15, Linux x86-64, RTX 5060 Ti 16 GiB, driver 595.112.07,
CUDA 13, Rust 1.88. Native runtime and plugins at 627e7f08. The local
preview archive with documentation was 5,056,876 bytes without model data.

The native engine finished the on-demand session faster on all three models.
vLLM delivered higher resident throughput on all three. The time savings
below apply to a single launch followed by 16 requests. A long-running
service can amortize the launch cost. See [higher-precision comparisons and
individual session times](summary.json).

| Checkpoint | MuxRT session s | vLLM session s | Time saved | MuxRT resident tokens/s | vLLM resident tokens/s |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 2.64 | 16.27 | 83.8% | 460.6 | 676.4 |
| Qwen3-0.6B | 4.88 | 15.15 | 67.8% | 255.9 | 279.6 |
| Qwen3-4B | 28.30 | 35.36 | 20.0% | 46.4 | 48.1 |

Each pair below lists MuxRT first and vLLM second. A single-token request
approximates time to first token. The 4B decode estimates are close enough
that the difference should not be interpreted as a reliable speed advantage.

| Checkpoint | First 64 tokens from launch s | Resident 1 token ms | Resident 64 tokens ms | Estimated decode tokens/s |
|---|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 0.55 / 14.81 | 11.18 / 6.43 | 137.32 / 94.59 | 497.3 / 714.8 |
| Qwen3-0.6B | 1.14 / 11.72 | 17.00 / 8.31 | 251.48 / 229.06 | 269.0 / 285.7 |
| Qwen3-4B | 7.62 / 15.41 | 100.19 / 35.88 | 1387.55 / 1331.57 | 49.0 / 48.6 |

## Workload and timing

The on-demand workload starts with a stopped engine and local data. Each
process handles 16 distinct prompts sequentially, generating exactly 64
tokens per prompt. Native time starts before CLI import, resolution and
startup of a persistent Rust SDK instance. vLLM time starts before library
import and includes engine initialization. Both timers stop when the last
token array arrives. Tokenization, external controller startup, downloads,
shutdown and rendering are outside the timed interval.

* Each engine has three independent process runs per checkpoint. Use the
  median of runs. The [raw inputs](../dflash-decode/qwen3-4b/ar.jsonl.gz)
  are the 16 records from repeat zero. Both Qwen models use the same token
  IDs (58–207 tokens). For SmolLM2 we decode the Qwen IDs with special
  tokens retained, then encode with the local SmolLM2 tokenizer without
  additional special tokens (68–574 tokens). Compare engines within a model.
* Each process continues with three resident repetitions. The 48 one-token
  probes and 48 full requests alternate order. Report median request
  latencies, total full-response tokens divided by their total duration,
  and 63 divided by the difference of mean request times as an estimate
  of decode speed. The one-token metric includes request completion.
* Greedy BF16 checkpoints, 1,024 context positions, two session slots,
  one active request, no cross-request prefix caching or draft. MuxRT uses
  FP32 activations and KV, with two BF16 terms for Tensor Core projections.
  The vLLM 0.35.0 baseline uses BF16, CUDA graphs, FlashAttention 2 and
  0.8 GPU memory utilization. vLLM selected its Transformers modeling
  backend for SmolLM2. Its optional FlashInfer precompiled package was
  absent. The external comparison environment had torch 2.14.0 and
  transformers 5.25.1. None of them ship in the native archive.
* The measurements used cached checkpoint objects and warmed compiler
  caches. First-time provisioning is a separate cost. For example, a
  development run on Qwen3-4B with an empty MuxRT object cache and an
  earlier worker took 36.70 seconds for the session. Both worker and cache
  state changed, so the difference cannot isolate the cost of installation.
* The Qwen3-0.6B vLLM runs are the [previous same-machine measurements](../native-stock/).
  They reference the original panel through the controller instead of
  embedding token IDs. The other two baselines were collected in this
  series. GPU timing runs were serialized. Engine order was not randomized.

## Shared service

The shared service prewarms three independently imported packages. It
interleaves the 16 requests from each model and compares each reply by ID
with the isolated SDK output. The first [shared run](first-shared.json)
completed 48 requests in 26.97 s including deployment resolution and
loading, excluding import. All three reached batch width two. A single
[nvidia-smi sample](worker-memory.txt) during this run recorded 2,468 MiB
for Qwen3-0.6B, 8,836 MiB for Qwen3-4B and 932 MiB for SmolLM2, or 11.95 GiB
in total. This is a point sample, not a peak estimate. The shared run tests
correctness and co-residency. There is no shared vLLM comparison.

A [second shared run](shared.json) saves all returned token arrays and the
maximum width seen by each request. Both runs matched every one of the
3,072 output tokens from isolated execution. The second run overlapped a
CPU reference check and is used for correctness only.

## Numerical scope

Across engines the first-token and complete 64-token match counts out of
16 were 15 and 7 on SmolLM2, 15 and 12 on Qwen3-0.6B, and 16 and 8 on
Qwen3-4B. For each model the independent CPU FP64 forward chose the native
token at the earliest differing position on the common prefix. See the
[SmolLM2](SmolLM2-135M-Instruct/earliest.json),
[small Qwen](Qwen3-0.6B/earliest.json) and
[large Qwen](Qwen3-4B/earliest.json) records. This spot check does not
establish general answer quality. A separate [CPU regression](../../../extensions/dense-cuda/tests/check.sh)
matched all eight generated tokens per prompt on both sides of the
projection threshold for all three models. GPU tests covered 96 projection
cases, grouped outputs, greedy ties, and interleaved paged KV writes.

## Reproduce

The external tools require Python. Build the standalone package and
extract it as described in the [quick start](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/README.md#quick-start).
Set APP to its root. The development replay also requires the environment
above, g++, OpenMP, nlohmann JSON headers and all three local checkpoints
with their original folder names. The replay checks [weight hashes](checkpoints.sha256),
primes both engines, interleaves new measurements and runs the mixed service.
Use a new output directory. To audit the archived timings and per-request
comparisons offline only the first command is needed.

```sh
python3 replays/benchmarks/native_stock/qualify.py replays/evidence/native-multi
replays/benchmarks/native_stock/replay.sh "$APP" "$HOME/models" ./new-results
```
