# Frozen 7c1fb019 on unseen paired inputs

The [protocol](protocol.md) was committed before generation. On one
RTX 5060 Ti, both engines used the same checkpoint per row, tokenizer,
BF16 KV, greedy decoding, 1024 context, two sequences, no pruning,
prefix reuse or speculation. vLLM 0.35.0 used full BF16 reduction for
BF16 and its standard compressed-tensors settings for NVFP4. The 4B
MuxRT runs explicitly enabled mixed scheduling. The 0.6B run used
the default scheduler.

## First pass

Values are vLLM → MuxRT. Rates are tokens/s. Brackets give 95%
percentile intervals for relative gains from 3000 paired resamples
of 32 request pairs. These intervals capture variation across inputs
within this run only.

| Model | Incoming TTFT ms | Incoming prefill | Ongoing decode | Short /32 | Lookup /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.6B BF16 | 25.10 → 19.06 | 27053 → 35620 (+31.7% [28.1,35.7]) | 254.59 → 268.14 (+5.3% [4.6,6.2]) | 17 → 17 | 4 → 5 |
| 4B BF16 | 155.43 → 139.78 | 4368 → 4858 (+11.2% [7.9,15.0]) | 44.63 → 49.65 (+11.3% [11.0,11.5]) | 29 → 29 | 30 → 30 |
| 4B NVFP4 | 46.03 → 38.85 | 14753 → 17476 (+18.5% [14.6,22.8]) | 108.39 → 120.27 (+11.0% [10.8,11.1]) | 22 → 22 | 18 → 18 |

All three retained every vLLM success. Only 0.6B gained an item
(lookup/3). Normalized answers differed on 8, 0 and 3 requests
respectively. At 4B the NVFP4 checkpoint lost 7 short and 12 lookup
answers relative to BF16 with no gains. Equal quality between engines
at one precision does not establish quality preservation across precisions.

Each pair starts a short request then introduces a 463–895 token
lookup after 110 ms. Each emits 64 tokens even after EOS. Scoring stops
at the first end marker. Prefill divides total incoming tokens by
summed incoming TTFT. Decode divides 32 × 63 by summed first-to-last
times on the initial requests. MuxRT uses internal dispatch completion
times and vLLM uses asynchronous host delivery. These are overlapping
service measurements with different timing boundaries. A CPU package
build overlapped part of the first 4B comparisons. The tasks share
templates with earlier panels and cannot establish general accuracy.

## Audit

From the repository root with tokenizers, numpy and the three local
checkpoint directories, run

```sh
T=replays/benchmarks/native_stock
PYTHONPATH="$PWD/$T" python "$T/check_blind.py" "$S" "$BF" "$FP"
```

For fresh trials use prefill_slice.py MODEL CLI OUT --quality-seed
2082451485 --slice-ms 0 and add --mixed for 4B. Run staggered_vllm.py
MODEL OUT --quality-seed 2082451485 in the vLLM environment and add
--full-reduction for BF16 with a separate VLLM_CACHE_ROOT. The audit
pins the original math-preview deployment. Keep fresh output separate.

## Reverse-order repeat

After the package build finished, repeat both 4B comparisons with
vLLM first, retaining the initial data above. These runs reuse the
same prompts and worker. They check sensitivity to order and the
concurrent build, without increasing the independent sample size.

| Model | Incoming TTFT ms | Incoming prefill | Ongoing decode |
| --- | ---: | ---: | ---: |
| 4B BF16 | 155.58 → 139.63 | 4364 → 4863 (+11.4% [8.2,15.1]) | 44.63 → 49.69 (+11.3% [11.1,11.6]) |
| 4B NVFP4 | 45.84 → 38.56 | 14812 → 17607 (+18.9% [14.48,23.75]) | 108.46 → 120.56 (+11.2% [10.96,11.36]) |

Both engines reproduced the same task totals in both orders.

| 4B | Copy /8 | Count /8 | Sort /8 | Add /8 | Lookup /32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 | 8 | 8 | 8 | 5 | 30 |
| NVFP4 | 8 | 8 | 4 | 2 | 18 |

The checker prints the exact lost IDs between precisions separately
from the matched-engine gate. Within each precision it rejects a
single lost reference success even if another answer improves.

The local paired-preview package passed release smoke checks, both
offline 4B recipe checks and the 0.6B qk-norm check. Its qk-norm
worker and the timed worker have identical objcopy -O binary images
(SHA-256 8941d65b9326e6564a0fe28d7a927b5573ea18a0c3d5b6b87877f2bcf304a84b).
