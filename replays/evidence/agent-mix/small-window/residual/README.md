# Qwen3-0.6B residual rounding on RTX 5060 Ti

The 1024-wide BF16 plan keeps the FP32 sum for the current RMS
normalization. Before the next residual addition it rounds the carried
value to BF16, including the final MLP residual. Previously the plan
applied that rounding only before the attention output addition.
The new post-attention normalization also rounds the individual
squares before the pairwise sum. These changes apply across the
entire model. The 4B plan keeps its existing reduction order.

The local vLLM 0.35.0 Qwen3 implementation calls RMSNorm with the
residual at both sites. The native fused_add_rms_norm definition in
vllm/ir/ops/layernorm.py forms the sum in FP32 and casts the carried
value to the input dtype. This comparison checks that precision
boundary. It does not establish identical fused kernels or logits.

## Results

Using the [parent inputs and controls](../README.md), both BF16
repeats exceeded the archived vLLM rates. Each row reports aggregate
tokens/s across 32 single-request generations. Host timing boundaries
differ as described in the parent protocol.

| Run | Engine | Prefill | Decode | End to end |
|---|---|---:|---:|---:|
| 1 | vLLM | 23605.74 | 277.76 | 261.95 |
| 1 | MuxRT | 25966.60 | 299.26 | 280.40 |
| 2 | vLLM | 23908.20 | 277.50 | 261.94 |
| 2 | MuxRT | 26418.09 | 303.10 | 285.48 |

Both repeats matched 24 of 32 vLLM completions in full. The original
panel retained 19/64 answers and the second panel rose from 21/64 to
22/64. The latter recovered lookup/8 where the first divergence from
the historical worker had been the second generated token. The
candidate retained every correct response from vLLM, the historical
FP32 KV worker and the previous BF16 worker. The second panel was
used for diagnosis, so it no longer serves as an unseen validation
sample. Absolute accuracy remains low.

The carry probe disabled both the residual rounding and the fused
square at the post-attention site. It retained the same scored
answers. Its FP32 residual behavior precludes using it for a
matched BF16 performance claim. The probe patch applies to b07535f5.

## Reproduction

Use the parent environment and build instructions. Run the current
plugin as round and the patched parent as carry. The checker uses
the archived worker hashes and compares both 4B mixed runs with the
earlier mixed worker. The CPU reference checks two short prompts.

```bash
for arm in carry round; do
    cli="$d/$arm/bin/muxrt"
    for panel in holdout quality; do
        python3 "$T/prefill_slice.py" "$S" "$cli" "$d/$arm/$panel.json" --staggered --slice-ms 0 "--$panel"
    done
    for suffix in '' 2; do
        python3 "$T/prefill_slice.py" "$S" "$cli" "$d/$arm/serial$suffix.json" --serial --slice-ms 0
    done
    bash extensions/dense-cuda/tests/check.sh "$d/$arm" "$S" qk-norm
    python3 "$T/prefill_slice.py" "$BF" "$cli" "$d/$arm/bf16.json" --mixed --peers --slice-ms 0
    python3 "$T/prefill_slice.py" "$FP" "$cli" "$d/$arm/nvfp4.json" --mixed --peers --slice-ms 0
done
python3 "$T/check_small_residual.py" "$S" "$BF" "$FP"
```
