# Independent KV append and decode concurrency

The device operator can append one token per sequence in the attention
kernel. The decoder selects it only for independent turns where the
number of query blocks fits the SM count and the grouped kernel is not
selected. Dependent prompts of eligible widths retain separate graph
slots. The CUDA test exercises both cache types, eight interleaved page
IDs, multiple head ratios and a page boundary. Two independent rows use
the new path, then a dependent suffix reads their cached data.

## Device experiment

Run from the repository root with CUDA 13 on the RTX 5060 Ti.

```sh
dir=replays/evidence/agent-mix/bf16-matrix/paged-readout/append
inc=src/plugins/devices/cuda/native/include
nvcc -O3 -std=c++17 --default-stream per-thread -arch=sm_120 -I"$inc" "$dir/compare.cu" -o /tmp/append-compare
/tmp/append-compare
nvcc -O3 -std=c++17 -arch=sm_120 -I"$inc" tests/fixtures/native_pages/attention.cu -o /tmp/append-check
/tmp/append-check
```

[Raw device times](rtx5060ti.txt) report microseconds per turn for separate
/ inline append. D is head width, H query heads, K KV heads, W sequences
and C bytes per cache value. Columns correspond to longest sequences of
16, 64, 128, 256, 512 and 1024 tokens. Each later row is one token
shorter. The probe uses zero inputs and a permuted page map. CUDA events
time 32 graph replays of 16 turns in each of four starts (separate,
inline, inline, separate). The probe forces both paths without grouped
attention and excludes graph setup. It isolates device costs.

The GPU has 36 SMs. At 128 tokens and D=128, H=16, K=8 with BF16 cache,
two sequences improved from 7.17 to 6.02 us, but four regressed from
7.82 to 11.01 us. At D=64, H=9, K=3, four sequences improved from 5.26
to 4.49 us. That case reached parity around 1024 tokens. The policy
uses a conservative block count. It does not model every context length
or promise a benefit on other hardware.

## Live comparisons

All rows compare against the vectorized `442ef7fd` worker with the same
stock FP32 vocabulary scores. The unrestricted experiment tried inline
append below the grouped kernel threshold without the SM check. The
limited worker is `ec1321cf`. Test setup and checkpoint paths match the
[parent replay](../README.md). All 32 sequences per checkpoint matched,
including across earlier builds.

| Worker | Checkpoint | Prefill % | Decode % | End to end % |
|---|---|---:|---:|---:|
| Unrestricted | Dense | −0.50 | 4.10 | 3.89 |
| Unrestricted | MoE | −0.54 | −0.71 | −0.71 |
| Limited | Dense | 0.19 | 2.53 | 2.41 |
| Limited | MoE | 1.17 | 0.76 | 0.76 |

The four-row MoE case exceeds 36 query blocks. The limited worker keeps
the original two launches there, so its timing difference is a control.
The sampled peaks remained 612 and 2884 MiB respectively.

## External references

The initial vLLM adapter [aborted](incomplete-vllm.txt) on an update with
a token count other than one. No complete panel existed. A diagnostic
now records the observed count on failure. The separate repeat kept the
same streaming requirement. No timing was reconstructed from that error.

The limited worker used the same optional BF16 vocabulary scores as
the earlier external comparisons. Observed gains in percent on
SmolLM2-135M-Instruct, reference first / native first, were as follows.

| Reference | Prefill | Decode | End to end | Peak MiB, native / reference |
|---|---:|---:|---:|---:|
| vLLM 0.35.0 | 112.09 / 90.81 | 11.75 / 11.95 | 17.42 / 17.91 | 612 / 688 |
| SGLang 1.0.0 | 78.49 / 54.30 | 4.29 / 4.24 | 9.13 / 8.38 | 612 / 1372 |

The [parent verifier](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bf16-matrix/paged-readout/verify.py) checked all twelve external order
results across three builds. Native sequences with BF16 scores were
unchanged across those measurements. Answer counts were still 1/32
for all engines, which limits the quality claim. All four latest
decode intervals fall below +15%. The archive deliberately fails the
external acceptance gate.
