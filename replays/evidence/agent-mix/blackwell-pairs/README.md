# Packaged Qwen3-4B on an RTX 5060 Ti

The Linux rc35 archive has SHA-256
`8ecf57746ea950a1fc078e08c98b58f536148eb113e9f3f40f5d59b4b15f23ef`.
Its dense worker includes compute_80 and compute_120f PTX. The latter
enables native FP4 conversion. During prefill the worker adds the MLP
output to the residual and prepares the next layer's input in one pass.
The resumed path regenerates that input from the saved residual.

On this GPU the three-trial medians were as follows, in tokens/s.
Each comparison uses the same public checkpoint in both engines, greedy
generation, BF16 KV, two simultaneous requests, no pruning, no speculation
and no prefix reuse. Reference runs used vLLM 0.35.0 with FlashInfer
available. Compare the [chat control](../recipe-pairs/README.md) and
[mixed-length control](../length-pairs/README.md) for raw reference trials.
Chat uses the earlier 288 MiB allocation. The mixed-length comparison
includes a reserved null block for vLLM so both have 128 writable pages.

| Workload | Precision | MuxRT prefill | vLLM prefill | Change | MuxRT decode | vLLM decode | Change |
|---|---|---:|---:|---:|---:|---:|---:|
| Chat | BF16 | 5510.22 | 5428.70 | +1.50% | 96.55 | 96.37 | +0.19% |
| Mixed lengths | BF16 | 5872.42 | 5863.60 | +0.15% | 95.56 | 95.23 | +0.34% |
| Chat | NVFP4 | 18452.53 | 15025.55 | +22.81% | 236.89 | 229.38 | +3.28% |
| Mixed lengths | NVFP4 | 21995.43 | 21197.18 | +3.77% | 231.10 | 223.03 | +3.62% |

These gains apply to the panels in aggregate. With two 960-token inputs,
prefill still takes longer than vLLM. Small BF16 differences may reflect
run-to-run variation. Each timing panel forces 64 tokens for each of 16
requests. The checker compares every token of each trial. The synthetic
mixed-length inputs test execution at the context boundary.

Both engines scored 137/384 plain MMLU-Pro answers and 28/32 short answers
in BF16, and 132/384 and 24/32 in NVFP4. All tested tokens matched at equal
precision. Quantization lowered both scores.

Use the original BF16 plain panel and the two complete checkpoint directories
as in the [recipe checks](../recipe-pairs/README.md).

```sh
T=replays/benchmarks/native_stock
Z=replays/evidence/agent-mix/blackwell-pairs
python "$T/check_blackwell_pairs.py" "$Z" "$BF" "$FP" plain.json --require-gains
python -m tests.plugins.native_grouped "$BIN" "$BF"
python -m tests.plugins.native_grouped "$BIN" "$FP"
```

The grouped regression pauses both prompts after four layers, cancels one,
executes another prompt and checks the remaining answer against an
uninterrupted control. Both packaged precisions passed on this device.
