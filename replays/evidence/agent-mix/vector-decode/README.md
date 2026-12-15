# Ordered single-token projections on RTX 5060 Ti

This replay evaluates the dense CUDA worker from `d7a2f512` under
the rc29 client. The local rc32 distribution passed the smoke tests
with the library path unset and generated 5 for 2 + 3 in both profiles
with CUDA 13 libraries available. The benchmark and packaged workers
share the stripped SHA-256
`bcbf5cee6e822f78f1e300c6d78bb6ff7655cb441530194558ee5dfcebbb9882`.

## Scope and method

The two arms within each precision used identical files and token IDs.
BF16 uses the original tied Qwen3-4B checkpoint. NVFP4 uses the
[local test artifact](../local-nvfp4/README.md). It has separate
embedding and head tensors, E2M1 weights and activations and one E4M3
scale per group of 16. No pruning or speculative decoding was used.
Both engines had BF16 KV storage with 16-token pages, a 1024-position
limit and capacity for two sessions. Tests issued one request at a time.
The reference used vLLM 0.35.0 with prefix caching off and its default
BF16 reduction settings. MuxRT used the same worker for both precisions.

The worker combines normalization with the post-attention residual,
consumes packed QKV directly in rotary embedding and writes normalized
activations in BF16. In single-token BF16 projections of width 2560
and 4096 each warp streams two output rows. Each 16-lane group uses
sequential FP32 FMA followed by an 8, 4, 2, 1 shuffle tree. The 9728-wide
down projection stays on cuBLAS. NVFP4 retains cuBLASLt and its own
dynamic activation packing.

## Accuracy

The checker uses archived vLLM choices on eight panels and the prior
32 short-answer tasks for each precision. Timed requests also check
the full token arrays against archived and freshly generated references.
Each subject-balanced panel contains 384 MMLU-Pro questions. The four
disjoint sets are evaluated both with and without an answer prefix.
Invalid choices count as misses.

| Precision | Plain | Answer prefix | Short answer |
|---|---:|---:|---:|
| BF16 | 568/1536 | 672/1536 | 28/32 |
| NVFP4 | 527/1536 | 627/1536 | 24/32 |

These scores agree between engines for each precision. The local
quantization fixture does lose accuracy relative to the BF16 source.
The evaluation is a regression check on known inputs. It does not
establish parity on arbitrary prompts, other checkpoints or concurrency.

## Paired client timings

Each engine ran three warm trials with 16 prompts per trial. Call
lengths alternated between one and 64 tokens. Prompt rate includes the
first token. Decode rate divides the remaining 1008 tokens by the
difference of the total elapsed times. The table shows trial medians.
The engines ran separately on the same card. Rates include client pipes
and are specific to the low-concurrency workload.

| Precision | Engine | First token ms | Prompt tok/s | Decode tok/s | End to end tok/s |
|---|---|---:|---:|---:|---:|
| BF16 | MuxRT | 32.97 | 4339.13 | 49.35 | 48.87 |
| BF16 | vLLM | 34.60 | 4134.96 | 48.61 | 48.11 |
| NVFP4 | MuxRT | 14.03 | 10199.87 | 117.41 | 116.23 |
| NVFP4 | vLLM | 14.76 | 9692.38 | 115.60 | 114.36 |

## Per-token timings

Each engine ran two more warm trials of the 16 prompts with 64
timestamps per request. MuxRT measures from request acceptance to
step completion. vLLM measures from submission to each engine delta.
These boundaries exclude the client pipe and differ slightly across
runtimes. Decode covers the interval from the first through the last
token. Wall rate includes the enclosing client call. Trial medians are
reported separately from the client estimates above.

| Precision | Engine | First token ms | Prompt tok/s | Decode tok/s | Wall tok/s |
|---|---|---:|---:|---:|---:|
| BF16 | MuxRT | 32.39 | 4417.32 | 49.44 | 48.95 |
| BF16 | vLLM | 34.06 | 4200.88 | 48.63 | 48.12 |
| NVFP4 | MuxRT | 13.52 | 10580.62 | 117.62 | 116.34 |
| NVFP4 | vLLM | 14.63 | 9780.11 | 115.64 | 114.32 |

The two measurement methods agree on the direction of both stage
differences in these trials. The decode margin is small and may vary
with system load. This single GPU result does not cover concurrent
traffic or the published NVFP4 checkpoint.

## Verification

From the repository root, use the first two commands for the archived
results. The last command rebuilds the worker and reruns the measurements
using the fixture paths and tools documented in the script.

```sh
z=replays/evidence/agent-mix/vector-decode
python3 replays/benchmarks/native_stock/check_vector_decode.py "$z"
python3 replays/benchmarks/native_stock/test_vector_decode.py
bash "$z/replay.sh"
```
