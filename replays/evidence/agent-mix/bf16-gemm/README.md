# Two BF16 projections with cuBLAS 13

This isolated Qwen3-4B experiment starts from the
[reciprocal worker](../layer-trace/README.md) on RTX 5060 Ti.
It uses cublasGemmEx with BF16 inputs and outputs for attention
output and MLP down projections above 16 rows, preserving the original
column order. It computes the full last layer so row counts are
preserved for library algorithm selection. The per-thread stream,
residual arithmetic and scalar decode path are unchanged. The
experiment adds a library dependency and does not measure its
workspace separately. The installed worker is unchanged.

One 16-request screening trial measured 32.71 ms to first token,
4373.65 prompt tokens/s, 50.35 decode tokens/s and 49.81 wall
tokens/s. The default vLLM results come from the previous run.
The six panels were all visible during development.

| Panel | cuBLAS candidate | Default vLLM | Different answers |
|---|---:|---:|---:|
| First plain | 136 | 138 | 7 |
| First prefix | 169 | 168 | 7 |
| Second plain | 155 | 155 | 1 |
| Second prefix | 179 | 181 | 5 |
| Third plain | 134 | 136 | 7 |
| Third prefix | 160 | 163 | 8 |

Four panels regress. Do not promote this variant. Using the same
library alone does not establish the same accumulation order.

After the layer-trace replay, keep its environment and set BLAS to
the CUDA 13 library root with include/cublas_v2.h and lib/libcublas.so.13.
The checker uses the frozen archive and previous baseline responses.

```sh
z=replays/evidence/agent-mix/bf16-gemm
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_bf16_gemm.py "$z"
```
