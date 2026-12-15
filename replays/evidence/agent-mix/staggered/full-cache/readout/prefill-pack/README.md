# NVFP4 prefill packing on RTX 5060 Ti

The Qwen3-4B CUDA worker in b7d712cb packs the QKV and gate/up
activations in RMSNorm. This removes 72 separate pack launches over
36 layers of uninterrupted prefill. Span attention still produces
BF16. A resumed prompt regenerates packed input from its own residual.
The archived trial and source rebuild had the same stripped SHA-256
`de0ad310945824e0dda5f62d22afc6d46aadec12650ba1f2387dd1a4eb21f7e4`.
Only the compiler temporary file name differed.

## Single request

Run `prefill_slice.py MODEL BINARY OUTPUT --solo --slice-ms 0`
with the [previous](../stable/README.md) and fused NVFP4 workers in
base, trial, trial, base order. The median service acceptance to
first completion for 960 input tokens was 40.039, 38.855, 38.959
and 39.962 ms respectively, with five measured requests per process
after warmup. All generated tokens matched.

## Staggered requests

The [same protocol](../../../README.md) uses a 32-token request
generating 48 tokens and a 960-token request generating eight, sent
110 ms later. The rates below measure input tokens divided by time
to first token and ongoing generation including contention. They
include service overhead. MuxRT uses its CLI service and vLLM its
async API. The vLLM 0.35.0 default and previous worker are archived
controls. Within each precision both engines use the same checkpoint,
greedy generation, BF16 KV, no pruning, no prefix reuse and no
speculation. NVFP4 uses an already quantized checkpoint.

| Precision | Worker | Incoming tokens/s | Ongoing tokens/s |
|---|---|---:|---:|
| BF16 | vLLM | 4691.85 | 42.17 |
| BF16 | Previous | 5302.93 | 48.19 |
| BF16 | Fused build | 5304.31 | 48.03 |
| NVFP4 | vLLM | 16718.04 | 106.32 |
| NVFP4 | Previous | 18237.43 | 118.15 |
| NVFP4 | Fused build | 18980.96 | 118.16 |

From the repository root with tokenizers installed, verify the receipts
using the corresponding local checkpoint directories.

```sh
T=replays/benchmarks/native_stock
python3 "$T/check_prefill_pack.py" bf16 "$BF" --require-parity
python3 "$T/check_prefill_pack.py" nvfp4 "$FP"
python3 "$T/check_prefill_pack.py" nvfp4 "$FP" --require-parity
```

Timing streams matched default vLLM. Full quality streams matched the
previous worker on 64 BF16 and 128 NVFP4 requests. BF16 retained all
control successes. NVFP4 scored 24/32 and 4/32 on the original tasks,
24/32 and 14/32 on independent tasks. The last command fails because
some vLLM controls solved additional items. The first differences
are at token zero. The fusion preserves this limitation.
