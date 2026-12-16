# Four short BF16 prompts in one projection pass

On RTX 5060 Ti with Qwen3-4B, all four prompts now share QKV, attention
output, gate/up and down projections in each layer. Two span launches
use separate causal boundaries and the original per-session page tables.
The decoder gathers each final hidden row separately for readout.
Mixed or longer openings retain the previous scheduling limit of two.
The [input rule](../../../../../../docs/interfaces.md) belongs to the
deployment. It changes the allowed opening width without changing
residency, deadline admission or decode offers.

## Labeled short workload

We repeated the [32 short tasks](../README.md#all-32-short-tasks) with
fresh services in both orders. Stock in the archived filenames denotes
the preceding two-prompt CUTLASS worker, tile denotes the new shared
worker with the same optional CUTLASS build flag. The combined batches
have 184 prompt tokens, so the new path uses standard BF16 GEMM for
the down projection. Both native executables use the same local version
label for this control. Worker hashes in the archives distinguish them.
The native CLI includes the scheduler changes in the shared build.
The baseline is vLLM 0.35.0 with the same BF16 checkpoint, BF16 KV,
full reductions, greedy sampling, no pruning, speculation or prefix reuse.

| Run | Service | Prefill tok/s | Decode tok/s | Delivered tok/s | Mean / P95 first token ms | Correct |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Two prompts | 3578.75 | 198.28 | 193.60 | 38.58 / 51.76 | 28/32 |
| 1 | Shared | 5162.90 | 198.02 | 195.69 | 35.62 / 36.12 | 28/32 |
| 2 | vLLM | 3719.54 | 192.06 | 188.65 | 43.48 / 61.98 | 27/32 |
| 3 | vLLM | 3936.07 | 192.39 | 188.98 | 43.92 / 60.86 | 27/32 |
| 4 | Shared | 5109.19 | 198.11 | 195.71 | 35.99 / 38.99 | 28/32 |
| 5 | Two prompts | 3608.90 | 198.13 | 193.52 | 38.31 / 51.68 | 28/32 |

All four native runs agreed on all 2048 generated tokens. MuxRT retained
every vLLM success and gained sort/2 in both orders. The client measured
38.80% and 29.80% more prefill tokens per second than vLLM, 3.10% and
2.98% more decode tokens per second. Against the preceding worker,
prefill improved by 44.27% and 41.57%. Decode changed by less than 0.2%.
These measurements include service overhead. The first two requests
waited longer for their first tokens in the shared pass (about 36 ms
versus 26 ms in the first order). The last two improved from about
51 ms to 36 ms. This test reuses a known panel of eight bursts.

## Same executable, default build

The shared-prefill-preview package was built without CUTLASS headers.
We imported once and changed only the optional `open_batch_expand` rule
in the resolved plan, in off/on/on/off order. The [control](width.json)
uses five groups for each length. Each contains four equal-length
synthetic inputs from truncated or repeated panel token IDs. All 440
generated token IDs per run matched. Each cell shows median milliseconds
to the last first token and median group mean first-token latency.

| Tokens each | Off | On | On | Off |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 38.80 / 29.21 | 19.95 / 19.94 | 19.99 / 19.98 | 38.37 / 28.84 |
| 8 | 39.14 / 29.44 | 22.73 / 22.72 | 22.93 / 22.91 | 39.06 / 29.42 |
| 16 | 44.36 / 33.45 | 24.11 / 24.11 | 23.39 / 23.38 | 44.09 / 33.17 |
| 32 | 47.09 / 35.44 | 27.06 / 27.03 | 27.35 / 27.34 | 46.95 / 35.44 |
| 48 | 53.31 / 40.01 | 35.99 / 35.98 | 35.55 / 35.54 | 52.94 / 39.89 |
| 64 | 54.08 / 40.70 | 45.15 / 45.13 | 44.64 / 44.63 | 54.23 / 40.95 |
| 80 | 69.43 / 52.11 | 54.32 / 54.31 | 54.30 / 54.28 | 69.40 / 52.21 |
| 96 | 70.35 / 52.88 | 62.97 / 62.93 | 62.99 / 62.97 | 70.21 / 52.85 |
| 112 | 87.87 / 65.97 | 72.55 / 72.53 | 73.00 / 72.97 | 88.16 / 66.21 |
| 128 | 88.93 / 66.85 | 81.97 / 81.96 | 82.14 / 82.13 | 89.31 / 67.02 |
| 129 | 107.38 / 80.61 | 107.37 / 80.64 | 107.69 / 80.80 | 108.03 / 81.17 |

Every sampled length through 128 improved time to the last first token.
At the sampled lengths from 64 to 128, the mean first-token latency
increased. At 129 the rule falls back to pairs. Deployments prioritizing
the first pair's response can omit `open_batch_expand` from the resolved
plan while keeping `open_batch_limit.generate` at two. The timing sweep
does not establish a universal crossover for unequal prompts or other GPUs.

## Reproduction

From the repository root follow the [parent setup](../README.md#reproduction).
Use the previous optional build at b375dfe8 as OLD and the new optional
build at fb303953 as NEW. Build both CLIs with the same version label.
CLI is the unmodified default shared-prefill-preview package executable.
Use a fresh directory and run one service at a time.

```sh
out=$(mktemp -d)
T=replays/benchmarks/native_stock
e=replays/evidence/agent-mix/bf16-kernels/short/shared
python "$T/short_tasks.py" "$out/tasks" "$BF" --stock "$OLD" --tile "$NEW"
python "$T/shared_opening.py" "$out/width.json" --model "$BF" --binary "$CLI"
python "$T/short_tasks.py" "$e/tasks" "$BF"
python "$T/shared_opening.py" "$e/width.json"
```

The installed four-session test also checks three and four inputs,
a 129-token fallback, generation against isolated requests and shrinking
decode groups. Run `python extensions/dense-cuda/tests/four.py ROOT MODEL`
for each of Qwen3-4B BF16, Qwen3-4B NVFP4 and Qwen3-0.6B BF16.
