# Qwen3-4B BF16 projection order and reduction policy

This is an isolated experiment on the RTX 5060 Ti. The installed
worker is unchanged. The [matched run](../matched-bf16/README.md)
supplies the original 398-tensor BF16 checkpoint and inference settings.
All three phase runs use the same model files, input IDs, GPU, context,
16-token pages and 288 MiB KV pool. There is no additional pruning,
quantization, draft model or prefix reuse.

## Rounding controls

The benchmark-only vLLM 0.35.0 worker reads PyTorch's
`allow_bf16_reduced_precision_reduction` inside the GPU process.
Observe leaves its default value unchanged. Full disables reduced
precision BF16 matmul reductions after device initialization. It
checks the setting in the worker after model startup. The main
comparison is with full because the native projections accumulate in
FP32. The default remains visible as a separate control. An enabled
flag permits lower precision reductions without requiring every GEMM
to use them. The flag does not describe every fused kernel.

The projection probe takes layer zero QKV, attention output, gate/up
and down weights and seeded BF16 input rows at six lengths. It compares
the native single-term projection rounded to BF16 with Torch linear
in the original column order. The packed mode permutes both operands
within 256 columns. Each dot product contains the same terms but the
accumulation order changes. Counts are differing BF16 output elements
summed over 24 arrays.

| Torch matmul setting | Original order | Packed order |
|---|---:|---:|
| Reduced precision allowed | 1874487 | 1881289 |
| Reduced precision disabled | 0 | 8754 |

## Complete inference

The historical [graph build](../bf16-output/README.md) supplies
the starting point. The span patch processes eight pages at a time in
reverse block order and keeps the existing causal mask. It stages keys
and values in the same shared tile. The ordered patch additionally keeps
projection columns in checkpoint order and uses the corresponding
activation order in both prefill and scalar decoding. Vocabulary
packing is unchanged. These experimental patches cover the original
Qwen3-4B checkpoint only.

Each timed worker ran one warmup and one pass of 16 prompts generating
64 greedy tokens, in observe, ordered, full order. Native timings begin
at request acceptance and vLLM timings before add_request. Single passes
and different timer boundaries limit interpretation.

| Worker | First ms | Prompt tok/s | Decode tok/s | Client output tok/s |
|---|---:|---:|---:|---:|
| vLLM observe | 34.147 | 4189.56 | 48.62 | 48.11 |
| MuxRT ordered | 33.681 | 4247.58 | 50.40 | 49.83 |
| vLLM full | 35.997 | 3974.32 | 48.62 | 48.05 |

All four development panels count invalid first-token responses as
misses. Each panel has 384 questions. The span run is included to
isolate the effect of changing column order.

| Worker | A plain | A prefix | B plain | B prefix |
|---|---:|---:|---:|---:|
| MuxRT span | 137 | 169 | 154 | 180 |
| MuxRT ordered | 137 | 170 | 155 | 180 |
| vLLM full | 137 | 170 | 155 | 181 |

The final panel fails. The projections alone cannot establish equivalent
end-to-end accuracy. The archived quality timings are excluded from
speed comparisons. The benchmark worker setting was applied by a local
runner during data collection. The replay uses the equivalent CLI flags.

## Reproduction

From the repository root set absolute paths in BIN20, BF16, PANELS,
VLLM_PYTHON and OUT as in the graph replay. Use a fresh output directory,
CUDA 13, Python with tokenizers and numpy, and the vLLM environment with
Torch 2.14.0+cu130 and safetensors.

```sh
z=replays/evidence/agent-mix/column-order
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_column_order.py "$z"
```

The second command checks the archive and its sibling references.
It reports the failed quality gate. Projection counts are verified
from summaries, and the replay reruns the actual element comparisons.
