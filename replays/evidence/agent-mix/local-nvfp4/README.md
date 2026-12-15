# Qwen3-4B NVFP4 integration on RTX 5060 Ti

This experiment used one local SafeTensors file on both engines. Its SHA-256
is `c551416efbba1563abe7cd5cee869a14d5756be56d987403283d87b59bcf43cd`.
It is a test fixture created outside MuxRT from the [BF16 source](../full-window/README.md).
We used the config and FP32 global scales from
[llmat/Qwen3-4B-NVFP4](https://huggingface.co/llmat/Qwen3-4B-NVFP4/tree/cb5ea585852382b572e1dc0e457329289aba261f),
the original BF16 tokenizer and a separate copy of the tied head.
Each original projection was packed with vLLM 0.35.0
`_custom_ops.scaled_fp4_quant` using the corresponding weight global
scale. Group scales were stored in logical row order. The published
checkpoint has a different hash and was excluded from this comparison.

Both clients consumed the same prompt IDs with greedy decoding on one GPU.
Both used all 36 blocks, E2M1 weights and activations, one E4M3 scale
per 16 values, BF16 KV, BF16 embeddings and head, 16-token pages, 1024
positions, at most two sessions, no pruning, prefix reuse or speculation.
The deployed vLLM log identified CutlassNvFp4LinearKernel on 144 fused
projections. MuxRT used optional CUDA 13 cuBLASLt. The CLI reported rc29
and loaded the separately built worker recorded in the native files.

## Numerical checks

On a 192-token probe, the initial cuBLASLt split-K reduction changed 109
BF16 outputs at projection eight even after matching packed activations.
Disabling split-K and matching reciprocal rounding gave exact equality on
all 144 projection inputs, active scales and outputs of that probe before
gate fusion. Subsequent four-lane packing and gate fusion retained every
generated token in the 16 native timing cases.

## Client results

Median of three warm trials. Each client timed one and 64 generated
tokens for the same 16 prompts in alternating length order. Prompt
rate includes selection of the first token. Decode rate divides 1008
remaining tokens by the difference of the two elapsed totals.
These are single-request estimates. Each engine ran its trials together.

| Engine | Prompt tok/s | Decode tok/s | Choice | Short answers |
|---|---:|---:|---:|---:|
| MuxRT | 10105.28 | 117.80 | 132/384 | 24/32 |
| vLLM | 9396.30 | 115.61 | 132/384 | 24/32 |

The two rates improved by 7.55% and 1.90% in this run. Timing varied
across processes. In an earlier two-trial run vLLM averaged 9840.37
prompt tokens/s. All 384 first tokens matched. One sorting answer
differed and both engines got it wrong. All 16 timed continuations
diverged before token 64. The same BF16 panel scored 138/384 and the
BF16 short answers scored 28/32. Quantization quality remains open.

## Replay

With the CUDA 13 runtime libraries visible, provide the same local fixture,
a native CLI, vLLM Python and the plain 384-question panel from the channel
experiment. The host Python needs tokenizers. No conversion is performed by
the worker or replay.

```sh
z=replays/evidence/agent-mix/local-nvfp4
export OUT=/tmp/muxrt-fp4-check
bash "$z/replay.sh"
python3 replays/benchmarks/native_stock/check_nvfp4.py "$z" "$MODEL" extensions/dense-cuda/qk-norm/plugin.json
```
