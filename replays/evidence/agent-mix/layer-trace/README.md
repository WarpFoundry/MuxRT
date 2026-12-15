# Qwen3-4B BF16 rotary frequencies on RTX 5060 Ti

A single arithmetic change on top of the [ordered worker](../column-order/README.md)
computes the reciprocal of a positive power for each rotary frequency.
The default installation is unchanged. Both engines read the original
398 BF16 tensors with no pruning, quantization, speculative decoding
or prefix reuse. Both have a 288 MiB BF16 KV pool with 16-token pages,
two 1024-token sessions and one outstanding greedy request.

## Layer comparison

A separate diagnostic build ran a seeded sequence of 192 IDs. A vLLM
GPU worker captured the input Q, K, V and output of FlashAttention
on each layer with reduced precision matmul reductions disabled.
The diagnostic and control calls both returned token 220.
For each layer diag.json (ordered) and alt.json (reciprocal) give
the number of unequal elements after BF16 rounding, affected rows
and maximum absolute error. The timed builds contain no trace hooks.

| Layer zero | Ordered | Reciprocal |
|---|---:|---:|
| Q | 84 | 12 |
| K | 22 | 0 |
| V | 0 | 0 |
| Attention output | 2395 | 98 |

Differences still propagate. At layer one, 92040 attention output
elements differ even with the reciprocal.

## Accuracy

The worker hash was recorded before selecting 64 more questions per
subject by the existing deterministic order, excluding all 768 prior
IDs. The two formats use the same questions. Development includes
the earlier held set because it influenced decisions. Scores count
correct first tokens out of 384, including invalid choices as misses.

| Set | MuxRT | vLLM full | vLLM default |
|---|---:|---:|---:|
| Development 1 plain | 137 | 137 | 138 |
| Development 1 prefix | 170 | 170 | 168 |
| Development 2 plain | 156 | 155 | 155 |
| Development 2 prefix | 181 | 181 | 181 |
| Fresh plain | 134 | 134 | 136 |
| Fresh prefix | 162 | 162 | 163 |

Full disables reduced precision BF16 matmul reductions to match native
FP32 accumulation. Default leaves the PyTorch setting enabled. Both
settings were read inside the vLLM GPU process. On the fresh plain
set, 113 native responses were invalid. Equal totals against full
include five different tokens on plain and six on prefix. The default
comparison fails both fresh checks. These samples cannot establish
general accuracy equivalence. They are now development data.

## Performance

Rates use the median of two warm trials per engine on 16 fixed inputs
of 58 to 207 tokens with 64 generated tokens. The order was native,
full, full, native, followed separately by two default trials. Prompt
rate divides total input tokens by summed time to first token, including
first-token selection. Native starts at acceptance and vLLM at request
submission. Decode covers the next 63 tokens. Wall includes client I/O.

| Engine | First ms | Prompt tok/s | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| MuxRT | 33.70 | 4245.77 | 50.37 | 49.79 |
| vLLM full | 36.21 | 3951.48 | 48.62 | 48.03 |
| vLLM default | 34.26 | 4176.44 | 48.62 | 48.11 |

The small prompt lead over default needs more trials and common client
timing before drawing conclusions about deployment.

## Reproduction

Use the environment and four panels from the [column order replay](../column-order/README.md).
Set DATA to the original MMLU-Pro test Parquet and install PyArrow
and jq. OUT must be an empty absolute directory. The replay produces
local arrays, generated panels and raw results. Only the compact
summaries, labels, input hashes and responses are archived. The
archive reuses the full development responses from column-order.
The checker reads the archive and sibling references and requires the
frozen binary hash. Rebuilds may have different hashes.

```sh
z=replays/evidence/agent-mix/layer-trace
python3 replays/benchmarks/native_stock/check_layer_trace.py "$z"
bash "$z/replay.sh"
```
