# Qwen3-4B prefill and decode on one RTX 5060 Ti

MuxRT rc37 (22acd8de) and vLLM 0.35.0 with FlashInfer used identical
checkpoint, config and tokenizer files within each precision. Both used
greedy generation, no pruning, no speculative decoding, no prefix reuse,
BF16 KV pages of 16 tokens and a 1024-token context. Timing requests
force 64 tokens including continuations after EOS. Prefill includes the
first emitted token. Decode counts the remaining 63 tokens per request.

Median throughput in tokens/s follows. Single replays the 16 synthetic
lengths individually for two passes with a fresh vLLM control. Chat and
lengths use three passes of eight pairs with the archived controls from
[chat](../recipe-pairs/README.md) and [mixed lengths](../length-pairs/README.md).
Only the mixed-length pairs give vLLM 291 MiB to account for its reserved
null block and match 128 writable pages. All other allocations are 288 MiB.

| Weights | Run | MuxRT prefill | vLLM prefill | Gain | MuxRT decode | vLLM decode | Gain |
|---|---|---:|---:|---:|---:|---:|---:|
| BF16 | single | 5453.45 | 5223.38 | +4.40% | 49.34 | 48.32 | +2.11% |
| BF16 | chat | 5517.48 | 5428.70 | +1.64% | 96.50 | 96.37 | +0.14% |
| BF16 | lengths | 6012.51 | 5863.60 | +2.54% | 95.60 | 95.23 | +0.38% |
| NVFP4 | single | 19337.18 | 16215.84 | +19.25% | 118.32 | 113.94 | +3.84% |
| NVFP4 | chat | 19087.88 | 15025.55 | +27.04% | 236.81 | 229.38 | +3.24% |
| NVFP4 | lengths | 22850.91 | 21197.18 | +7.80% | 230.63 | 223.03 | +3.41% |

For two 960-token inputs, median time until both first tokens arrived fell
from [rc35](../blackwell-pairs/README.md) at 317.576 ms to 308.320 ms
in BF16 (vLLM 314.220 ms), and from 85.595 ms to 81.127 ms in NVFP4
(vLLM 82.165 ms). Paired BF16 decode margins below 0.4% need independent
interleaved trials before claiming a repeatable speedup.

## Output checks

Every tested timing continuation matched the corresponding control.
The synthetic lengths exercise boundaries only. On the separate paired
quality panels both engines produced identical first-token choices and
identical short-answer sequences within each precision. BF16 scored
137/384 on plain MMLU-Pro and 28/32 on short answers. NVFP4 scored
132/384 and 24/32. Switching checkpoints reduced observed accuracy.

The rc36 directory preserves failed single-session runs for diagnosis.
The 8- and 15-token prompts diverged in isolation at both precisions.
These runs are excluded from all rates. rc37 keeps causal span arithmetic
for short multi-token prompts even when no other request is active.

Long prefills reuse KV page indices and skip unused final-layer query
and projection rows while retaining all KV writes. The BF16 projection
guard compares representative first-layer rows for a shape and falls
back on mismatch. This sample cannot guarantee equality for every input
or device. NVFP4 packing is checked against scalar codes and scales.

## Reproduction

Use the checkpoint directories and plain choice panel from the linked
chat run. To record singles, generate lengths.json separately for each
checkpoint using length_panel.py as in the mixed-length run. Pass
`--single-panel lengths.json --audit-config --repeats 2` to phase_bench.py
without `--pairs`. For vLLM use `--vllm-block-size 16 --vllm-bf16-reduction observe --vllm-dtype bfloat16 --vllm-kv-mib 288`.

```sh
T=replays/benchmarks/native_stock
python "$T/check_long_prefill.py" replays/evidence/agent-mix/long-prefill "$BF" "$FP" plain.json --require-gains
```

Local Linux x86_64 rc37 archive SHA-256
`c2a36408b89347e3e013eb4b649e9c721a8a4fd6949d7189e33f5a8830867092`.
