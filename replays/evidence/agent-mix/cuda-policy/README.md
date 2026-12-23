# CUDA launch policy for grouped paged attention

The Linux rc27 archive built from a216720c has SHA-256
`a84cf55188f8694216eb2e219aa0512c96ae6e3ca547a0623294acb67a7473be`.
The [device helper](../../../../src/plugins/devices/cuda/native/include/muxrt/launch_profile.hpp)
queries the active device and compiled kernels during worker initialization.
It records SM count, register and shared memory requirements and maximum
resident blocks per SM. The [attention implementation](../../../../src/plugins/devices/cuda/native/include/muxrt/paged_attention.cuh)
selects the largest of four, three and two heads that divides the query
to KV head ratio. It chooses loop unrolling by two when that permits more
resident blocks than unrolling by four. This is an occupancy heuristic.
Occupancy alone cannot predict latency.

The dense decoder holds the plan and reports the selected kernel resources
under `attention_plan` in its load report. The host and scheduler require
no attention-specific code. The plan starts grouping at four or more rows
once the grid can supply a block per SM. Four-head groups retain the
previous 16-row crossover as an upper bound. Other page widths, unsupported
head ratios and single-token decode retain their existing paths. The
standalone CUDA entry point retains its original policy.

## RTX 5060 Ti

CUDA 13 compiled compute_80 PTX. The device has 36 SMs. The table shows
only cases where the selected kernel differs from the prior one. Timings
include KV append and attention. All 100 outputs matched bit for bit.
The interleaved page test additionally checks both unroll factors against
single-token execution, including the committed KV contents.

| Head dimension / query heads / KV heads | Group | Unroll | Minimum rows | Resident blocks/SM | Faster / changed | Median speedup |
|---|---:|---:|---:|---:|---:|---:|
| 128 / 32 / 8 | 4 | 4 | 5 | 1 | 2 / 2 | 1.79× |
| 128 / 16 / 2 | 4 | 4 | 9 | 1 | 0 / 0 | — |
| 128 / 16 / 8 | 2 | 2 | 5 | 2 | 14 / 16 | 1.59× |
| 64 / 9 / 3 | 3 | 2 | 12 | 2 | 14 / 14 | 1.86× |
| 64 / 16 / 4 | 4 | 2 | 9 | 2 | 14 / 14 | 1.42× |

The [initial measurements](initial.csv) used three batches per kernel.
Some timings varied substantially even for identical launches. The
[repeat](kernels.csv) added 256 long-prefix warmups per shape and uses
the median of seven alternating batches of 50 launches with five warmups
per batch. For a 768-token prefix at 128 / 16 / 8, two cases still
regressed. Eight rows took 88.95 versus 80.58 microseconds and 16 rows
took 112.01 versus 109.51. The first run had regressions at 16 and 32
rows. More data is needed before specializing the long-prefix threshold.

## Qwen3-0.6B original BF16 weights

The two Qwen3 models share a tokenizer. Both use the same 16 frozen
prompts, three passes, one outstanding request, 64 greedy output tokens
and no prefix caching. Each engine has two slots of 1024 tokens. With
28 layers, eight KV heads of width 128 and two bytes per BF16 element,
vLLM 0.35.0 needs 224 MiB for 2048 tokens. The initial 288 MiB trial
allowed 2624 tokens and was excluded. MuxRT uses FP32 KV at twice the
byte cost for the same token capacity. Internal first-token boundaries
differ between engines, as in [the prior comparison](../bf16-gate/README.md).

| Worker | First token ms | Prompt tok/s | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| rc26 | 12.193 | 11733.11 | 281.47 | 270.47 |
| rc27 | 11.052 | 12944.93 | 278.67 | 269.22 |
| vLLM BF16 | 8.680 | 16481.54 | 285.72 | 278.89 |

Prompt throughput increased by 10.33% over rc26. Decode fell by 1.00%
and wall throughput fell by 0.46%. No single-token kernel changed.
Neither phase beats vLLM on this configuration.

Qwen3-4B retained all previous 64-token continuations. It measured
57.773 ms to first token, 2476.30 prompt tokens/s and 50.52 decode
tokens/s. Its 58–207 token prompts select the same kernel as rc26.
The 6- and 18-token CPU FP64 comparisons passed for Qwen3-0.6B and
SmolLM2-135M-Instruct. Qwen2.5-Omni-3B matched the [archived native
result and four EOS checks](../bf16-gate/omni.json).

In a separate client run using one-token and 64-token requests, the
0.6B first-token means were 12.677 ms (rc26), 11.564 ms (rc27) and
7.616 ms (vLLM). All 16 full native continuations and all 1,536 native
first-token predictions matched across releases. Correct counts on
the four development panels of 384 questions were 33, 87, 43 and 93
for both native workers. vLLM scored 33, 87, 44 and 93. The two plain
panels had 247 and 244 invalid native answer letters. These count as
misses and limit the usefulness of the format for this small model.
rc27 misses one quality floor and both phase targets.

## Replay

Use the repository root with CUDA 13, Python 3.11+, tokenizers and numpy.
Set BIN26 and BIN27 to the unpacked CLI paths, SMALL and FLAGSHIP to the
respective BF16 model directories, and VLLM_PYTHON to the vLLM 0.35.0
interpreter. Supply the same four [panel files](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bf16-gate/replay.sh).
The replay writes fresh results in the working directory. The checker
below validates the archived files, including both sets of kernel timings.

```sh
folder=replays/evidence/agent-mix/cuda-policy
bash "$folder/replay.sh"
python3 replays/benchmarks/native_stock/check_cuda_policy.py "$folder"
python3 -m tests.plugins.native_paged_attention
```
