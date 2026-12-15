# Corrected BF16 prefill tile selection

The dense CUDA plugin at c368c0b7 can use a 16-row by 128-channel
block instead of 32 by 64. Each warp still accumulates 16 by 32 in
the same order. The two BF16 activation terms, FP32 accumulators, KV
storage and packed scratch strides are unchanged. The wide gate kernel
zeros the missing half of a padded activation tile before down projection.

The decoder compares the two grids for pure corrected BF16 loads when
each projection is aligned to 128 channels and a 16-row grid saves
half a tile. It skips the first 32 rows and keeps the existing W8 warp
comparison independent. For each eligible 32-row bucket and projection
site it alternates the first six layers, uses the standard kernel for
the rest of the first pass, then selects the lower median CUDA event
time at the existing completion barrier. The decision lives in the
loaded decoder. No additional forward pass or persistent tuning file
is required.

## RTX 5060 Ti 16 GiB and Core Ultra 7 265K

CUDA 13, compute_80 PTX. The rc29 Linux package SHA-256 was
`3fd231c51ba46488db0239a430ccb47f1ea45411241bbc565b02b3a776216017`.
The CUDA benchmark compared all bytes including padding on eight
projection shapes and eleven lengths. All 88 matched. Each kernel ran
four warmups and 35 measured iterations. The wide grid was faster in
56 of 80 eligible cases and zero of eight 497-row controls.

## One-token requests

Each model ran in four fresh services in rc28, rc29, rc29, rc28 order.
Each process received the same 16 prompts for one warmup pass and five
measured passes. Rates divide input tokens by median total time over
ten measured passes per build. Four prompts (65, 135, 136, 207 tokens)
were eligible. Client timing includes pipe overhead. The short sample
cannot establish a general speedup.

| Model | Interval | rc28 prompt tok/s | rc29 prompt tok/s | All | Eligible | Other |
|---|---|---:|---:|---:|---:|---:|
| 0.6B | Service | 12949.87 | 13095.12 | +1.12% | +4.93% | −0.19% |
| 0.6B | Client | 12624.43 | 12665.30 | +0.32% | +4.17% | −0.91% |
| 4B | Service | 2463.26 | 2495.86 | +1.32% | +5.03% | +0.09% |
| 4B | Client | 2441.82 | 2472.38 | +1.25% | +5.10% | +0.03% |

## Full generation

With inherited CPU placement and one outstanding request, the same
16 prompts ran for 64 greedy tokens each. The reference was the
[rc28 inherited run](../host-affinity/README.md). All 112 rc29
completions and all 768 one-token requests including warmups matched
the corresponding reference tokens. Both single and queued 4B runs
matched at 16 additional chunk and tile boundaries. These checks do
not establish accuracy on a broader task panel.

| Model | Passes | First token ms | Prompt tok/s | Decode tok/s | Client output tok/s | P99 gap ms |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B | 4 | 10.969 | 13045.26 | 288.29 | 278.04 | 6.582 |
| 4B | 3 | 56.800 | 2518.69 | 50.56 | 49.10 | 20.131 |

The 0.6B decode rates varied from 255.89 to 294.82 tok/s and P99 rose
from 3.819 ms. Decode does not use the new grid. These runs cannot
attribute the timing variation to the kernel change. Both prompt rates
still trail the prior [vLLM runs](../cuda-policy/README.md).

## Reproduction

Run the following from the repository root with Python, numpy and
tokenizers to audit the archived files.

```sh
python3 replays/benchmarks/native_stock/check_bf16_depth.py replays/evidence/agent-mix/bf16-depth
```

For a new run, set CUDA_HOME, BIN28, BIN29, SMALL and FLAGSHIP to
absolute paths for the toolkit, both release executables and the local
Qwen3-0.6B and Qwen3-4B directories. From an empty output directory
run `bash /path/to/bf16-depth/replay.sh`. The script writes CSV and
raw JSON. The checker expects gzipped JSON files and the sibling
host-affinity reference directory.
