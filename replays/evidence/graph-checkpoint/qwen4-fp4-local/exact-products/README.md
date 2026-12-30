# Exact NVFP4 block products

The vector reader multiplies E2M1 codes by E4M3 block scales. The product
has at most six significant binary digits. Its nonzero magnitude ranges
from 2⁻¹⁰ to 2,688, entirely within the normal range of BF16. Rounding it
to BF16 and expanding it to FP32 therefore preserves the bits. The reader
now uses the product directly. Global gains, input rounding, accumulation
and raw weight formats are unchanged.

Run `bash extensions/mixed-moe/check-experts.sh MODEL LAYOUT` from the
repository root. A CUDA test compares all 16 codes times 254 finite scale
encodings in all four vector positions to the scalar BF16 implementation.
It checks both signs of zero. Projection tests also cover mixed nibbles,
misaligned buffers and short reductions.

## Measurements on RTX 5060 Ti

Run the [service procedure](../lookup-tiles/#reproduction) with the
[A16 plan](../routed-batches/a16.json), base 23139ce6 and the recorded
[binaries](binaries.sha256). Each row is a fresh process with five rounds,
two warmups per length per round and one measured request at each length.
Each cell shows median client TTFT in ms and decode tokens/s over the
next 15 intervals. All 180 responses matched saved IDs and scores.

| Process in order | 16 | 128 | 512 |
|---|---:|---:|---:|
| base1 | 144.50 / 52.78 | 680.36 / 49.25 | 2350.12 / 41.69 |
| exact1 | 252.13 / 43.62 | 666.52 / 44.01 | 2419.32 / 39.05 |
| exact2 | 140.19 / 60.54 | 573.42 / 56.04 | 2001.64 / 47.73 |
| base2 | 159.61 / 49.56 | 607.42 / 52.34 | 2063.41 / 45.65 |

The two pairs disagree at 16 and 512 tokens. There is no consistent
service speedup. In separate [CUPTI captures](../../../../benchmarks/decoder_panel/q4-speed/)
the routed projection kernels took less time in both phases at every
length. One trace per worker limits precision.

| Tokens | Prefill ms, base → exact | 15 decode steps ms, base → exact |
|---|---:|---:|
| 16 | 40.678 → 39.797 | 48.954 → 47.651 |
| 128 | 219.693 → 216.391 | 48.961 → 47.638 |
| 512 | 810.172 → 799.691 | 48.972 → 47.651 |

Run each capture before that worker's first service run. Use the 4096-byte
marker and `bash waves.sh DEVICE.json WORKER.tsv` to group the trace by
length, phase and symbol, with call count and duration in ns. GPU IDs
in logs are anonymized. Run `bash check.sh` here to verify summaries,
call counts and replies. It prints routed projection and attention
times in ms. The latter are a control for the separate attention trial.
