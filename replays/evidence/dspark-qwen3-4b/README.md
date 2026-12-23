# DSpark on Qwen3-4B

The fastest tested configuration matching the original DSpark evaluator on every prompt used the native PyTorch RMS reduction, fused the following BF16 normalization and gain, and cached the draft Markov head's token-conditioned biases. MuxRT served **155.99 output tokens/s** compared with **150.30** from the unmodified reference. The five paired panel throughput ratios ranged from **1.0369 to 1.0395**. Full generated token sequences matched in all 70 trials. [Results](affine.json) · [Raw service traces](affine.jsonl.gz)

| Evaluation arm | Output tokens/s | Exact sequences vs stock upstream | Exact sequences vs independent stock AR |
| --- | ---: | ---: | ---: |
| Transformers autoregressive generation | 42.18 | 35/70 | 70/70 |
| Official DeepSpec DSpark evaluator | 150.30 | 70/70 | 35/70 |
| MuxRT, upstream draft sampling | 149.93 | 70/70 | 35/70 |
| MuxRT, cached Markov | 153.77 | 70/70 | 35/70 |
| MuxRT, cached Markov and fused draft RMS | 155.07 | 70/70 | 35/70 |
| MuxRT, cached Markov and target affine RMS | **155.99** | **70/70** | 35/70 |
| Previous row plus fixed-width target and draft MLP graphs | 154.80 | 70/70 | 35/70 |
| Cached Markov, fully fused target RMS and grouped target projections | 164.26 | 40/70 | 40/70 |

**The entire panel contains 14 distinct prompts.** The 70 trials repeat the same frozen eight GSM8K prompts and two prompts each from MATH-500, MBPP and MT-Bench five times. The single RTX 5060 Ti ran the three arms sequentially at batch 1, greedy decoding, threshold 0.3 and a 64-token cap. Timings include prefill and, for MuxRT, service dispatch. Two warmup requests precede timing. Exact-sequence counts measure reproducibility within that panel. Downstream answer accuracy and long-generation quality require separate measurements. [Frozen setup and reference results](initial.json) · [Standalone setup](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/dspark/README.md) · [Operator ablations](target-fusion-ablations.json)

The stock official and MuxRT paths both diverged from independent stock AR on seven prompts. The first differing positions had BF16 target logits tied or separated by one BF16 increment. In a separate experiment all three arms used BF16 vocabulary weights with FP32 GEMM output. MuxRT then matched the correspondingly configured official evaluator on 70/70 trials and independent AR on 60/70. Exact AR deviations remained on MBPP/1 and MT-Bench/0. The matched-precision throughputs were 42.31 for AR, 146.41 for official DSpark and 148.25 for MuxRT. [First-divergence logits](first-divergence-logits.json) · [Matched-precision experiment](precision/report.json)

Reproduce the selected package using the setup and pinned releases from the benchmark README and a fresh package directory on the same filesystem as the checkpoints.

```bash
python replays/benchmarks/dspark/benchmark.py stage \
  --target "$TARGET" --draft "$DRAFT" --output "$PACKAGE" --context 320 \
  --norm "$AXON_RUNTIME/norm.py" --norm-mode affine \
  --selector "$AXON_RUNTIME/dspark_markov.py"
```
