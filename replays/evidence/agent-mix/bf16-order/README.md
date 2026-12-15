# Qwen3-4B BF16 reduction order and projection shape

These isolated builds use the rc20 CLI, CUDA 13 and cuBLAS on RTX
5060 Ti. Both extend the [output and down experiment](../bf16-gemm/README.md).
They retain all 398 original BF16 tensors, BF16 KV, a 288 MiB KV pool,
1024 context, two session slots, greedy generation and no speculative
decoding or prefix reuse. Neither is the installed worker.

## Numerical checks

We traced vLLM 0.35.0 and Torch 2.14.0+cu130 with the default BF16
reduction policy. The worker records calls to Inductor extern_kernels.mm
during a seeded 192-token request. Each layer has four products.
A separate run captures the FlashAttention inputs and outputs.

Gate uses grouped RMS reductions, explicit multiply rounding for
the input norm, a different reduction for post-attention, fused rotary
multiply-adds, CUDA fast division for SwiGLU and the
[128-key attention kernel](../default-trace/README.md).
The reduction patterns were checked against the locally compiled
Qwen3 graph. They are specific to this shape and compiler configuration.

Each gate.json row counts differing Q, K, V, input norm, post norm and
SwiGLU elements when replaying recorded matrix outputs. All are zero.
In actual.json the instrumented Gate worker starts from token IDs alone.
The Q, K, V and attention arrays match after BF16 rounding in all 36
layers. The final token was 220. These intermediate comparisons cover
one sequence. The timed workers have no trace code.

## Shape control

Gate still splits prompts at 256 rows. Joint accepts 1024 rows at
once and uses cuBLAS for the two remaining contiguous projection
groups, QKV and gate/up, in prefill above 16 rows. Both use the
original scalar decode path from the ordered BF16 experiment.
Joint verifies contiguous projection storage when loading weights.
Both use identical context and KV budgets. Larger temporary buffers
raise the declared device residency from 8497 to 8758 MiB. Maximum
sampled residency in the phase harness rose from 8334 to 8590 MiB.

| Development panel | Gate | Joint | Default vLLM |
|---|---:|---:|---:|
| First plain | 138 | 138 | 138 |
| First prefix | 167 | 168 | 168 |
| Second plain | 155 | 155 | 155 |
| Second prefix | 181 | 181 | 181 |
| Third plain | 136 | 136 | 136 |
| Third prefix | 163 | 163 | 163 |

Gate differed on ten first tokens. Five prompts exceeded the chunk
size and five had 63 to 95 rows. Joint matched all 2304 first tokens
including invalid choices. The two formats share question IDs.
These panels have been used for development. Matching single tokens
does not prove equivalence of long generations.

One screening trial of Joint on 16 prompts yielded 4330.31 input
tokens/s through the first token and 50.34 decode tokens/s.
Compare the same client timing and check unseen data before promotion.

## Reproduction

Use the environment and output tree from the bf16-gemm replay.
Allow several GiB of temporary space for local tensors. The checker
validates the frozen archive against sibling references. Replays write
fresh raw traces and panels outside the repository.

```sh
z=replays/evidence/agent-mix/bf16-order
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_bf16_order.py "$z"
```
