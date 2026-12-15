# Fused NVFP4 decode normalization on RTX 5060 Ti

The rc37 host with worker 4dd89140 packs the normalized inputs to the
QKV and gate/up projections inside the RMS kernels. This removes two
standalone launches per layer during decode. The deployed device
reservation remains 4,462 MiB. No extra weight layout is required.

Both engines use the [public NVFP4 recipe](../recipe-pairs/README.md),
BF16 KV, 16-token pages, 1,024 positions, greedy generation without
prefix reuse, pruning or speculation, and 64 forced output tokens for
timing. The reference is vLLM 0.35.0 with FlashInfer. Native runs have
three warm trials. Archived vLLM controls have two single-request trials
and three paired trials. The [single](../long-prefill/README.md) and
[mixed](../length-pairs/README.md) fixtures use the same synthetic
lengths. The mixed pairs match 128 writable KV pages by accounting for
the reserved null block on vLLM. The archive omits instance lifecycle
metadata containing device UUIDs.

| Median tokens/s | Native prefill | vLLM prefill | Gain | Native decode | vLLM decode | Gain |
|---|---:|---:|---:|---:|---:|---:|
| Single | 19406.71 | 16215.84 | +19.68% | 119.86 | 113.94 | +5.19% |
| Paired chat | 19094.89 | 15025.55 | +27.08% | 241.92 | 229.38 | +5.47% |
| Paired mixed | 22973.42 | 21197.18 | +8.38% | 234.04 | 223.03 | +4.93% |

The [previous paired worker](../decode-pages/README.md) measured 237.61
and 233.22 decode tokens/s. These successive runs support a smaller
incremental change than the full engine comparison. The mixed-length
difference falls within earlier run-to-run variation.

All timed tokens matched. The paired quality runs matched the frozen
vLLM controls on every first-token choice (132/384 correct) and every
forced short-answer sequence (24/32 correct). These results apply to
the NVFP4 checkpoint only. The CUDA fixture compares residuals, codes
and scale bytes for both graph widths, both RMS variants, with and
without residuals, at four input scales. All 32 cases passed.

Use the BF16 plain choice panel to reconstruct the fixed prompt panel
as in the linked recipe audit.

```sh
python replays/benchmarks/native_stock/check_decode_rms.py "$FP" plain.json
python3 -m tests.plugins.native_paged_attention
```
