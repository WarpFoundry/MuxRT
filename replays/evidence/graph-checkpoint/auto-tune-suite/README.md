# Auto-tuned BF16 pairs against vLLM and SGLang

On 2026-12-21, both checkpoints failed qualification. Both selected
`combined_contiguous` with 512 prefill rows. MuxRT used the installed
decoder-memory-27138b8 host, builder updates and CUDA worker from 608ce8d6.
AxonMill e882219 tuned the two pairs with `--auto-tune --max-session-mib 128
--capacity 640 --keep-exports --audit-weights`. AxonMill 0fdd6a5 verified
the selections against external captures. The [suite runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/graph_suite.py)
used the prebuilt pairs. Trial records and weight audits were copied before
removing the temporary pairs.

One RTX 5060 Ti, one active request, BF16 weights and KV, greedy sampling,
no pruning, prefix reuse or speculation. Use the [dual reference protocol](../dual-reference/)
and the [suite instructions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/graph-runtime.md#qualify-multiple-checkpoints-on-one-gpu).
Both imports agreed on all 384 answers per checkpoint. The ONNX deployment
provided timings after the pair identity checks. Pooled speed ratios divide
reference latency by MuxRT latency at 16, 128 and 512 prompt tokens. The
first token and the following 15 tokens are timed separately. Each order
must also pass on its own.

| Checkpoint | Engine | Correct native / peer | First token | Decode | Peak MiB native / peer |
| --- | --- | --- | --- | --- | --- |
| SmolLM2-135M-Instruct | vLLM 0.35.0 | 44 / 43 | 2.297 / 1.972 / 0.886 | 0.932 / 0.920 / 0.841 | 546 / 634 |
| SmolLM2-135M-Instruct | SGLang 1.0.0 | 44 / 44 | 2.368 / 2.063 / 1.070 | 0.821 / 0.865 / 0.782 | 546 / 1218 |
| Qwen3-0.6B | vLLM 0.35.0 | 86 / 87 | 1.745 / 1.152 / 0.945 | 0.943 / 0.935 / 0.908 | 1474 / 1762 |
| Qwen3-0.6B | SGLang 1.0.0 | 86 / 87 | 1.445 / 0.981 / 0.857 | 0.895 / 0.913 / 0.869 | 1474 / 2358 |

Against SGLang, SmolLM2 gained one answer and lost one. Qwen3 lost one
against SGLang and lost two while gaining one against vLLM. All four
comparisons missed decode parity at all three prompt lengths. Memory stayed
below both references. No deployment was promoted.

Replay from the MuxRT checkout with the 0fdd6a5 verifier. A valid negative
decision returns 1. The verifier independently reconstructs each internal
choice from two runs before checking the external comparisons.

```sh
D=replays/evidence/graph-checkpoint/auto-tune-suite
"$VERIFIER" check-decoder-suite-v1 --require-selection \
  --workload smol "$D/smol/labels.json.gz" "$D/smol" \
  --workload qwen replays/evidence/agent-mix/channel/labels.json.gz "$D/qwen"
```
