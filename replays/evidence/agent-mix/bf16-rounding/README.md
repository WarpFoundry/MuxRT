# Packed normalization on the shared dense CUDA decoder

The Linux rc26 archive built from c78f15c5 has SHA-256
`97bdf23f2051926862fc27519fd7c5eb43ae2ff48f28f7eaa207e47accd9cb4d`.
The [dense decoder](../../../../extensions/dense-cuda/decoder.cuh)
owns its normalization scratch and projection launches. Neither scheduler
nor CLI receives a new model-specific parameter. The plugin selects the
kernel by input width, row count and projection layout. The accelerated
widths are 1024, 2048 and 2560. These CUDA specializations have no
model-name check. Other widths retain the separate operations. This is
a fixed set of implementations validated on one RTX 5060 Ti.

## Kernel measurements

Normalization and packing previously wrote and read a normalized FP32
matrix before splitting it into BF16 terms. The fused path keeps the
original FP32 reduction order, transposes eight rows of 32 elements
per group of 256 in shared memory and writes directly to projection
scratch. A stride of 36 floats distributes each warp's transposed reads
across 32 banks. For width 2560 this costs 11,520 bytes of additional
shared memory per block and avoids eight bytes per normalized element
in global memory. The last tile explicitly clears padded rows.

[Kernel timings](kernels.csv) are CUDA event means in microseconds
over 300 launches following 12 warmups. The benchmark compares every
output byte, including the final tile's padding. Separate CUDA tests
also check untouched buffer tails and the 3072-wide fallback with and
without a correction term.

All 66 configurations were faster and bit-identical. Median speedups
across 11 row counts for widths 1024, 2048 and 2560 respectively were
2.23×, 2.70× and 2.84× with correction and 1.84×, 1.96× and 2.01×
without correction.

## End-to-end scope

[rc25](../bf16-gate/README.md) and rc26 used the same original BF16
Qwen3-4B checkpoint, 16 single-request prompts and 64 generated tokens,
three passes each. The median first-token time moved from 58.179 to
57.763 ms. Prompt throughput rose from 2459.01 to 2476.72 tokens/s.
Decode moved from 50.58 to 50.56 tokens/s. All continuations and all
1,536 first-token answers matched rc25.
The internal prefill rate still trails the recorded vLLM baseline of
4174.44 tokens/s. The release retains FP32 KV and corrected projections.

Both 6-token and 18-token inputs matched the FP64 CPU
reference for Qwen3-0.6B (width 1024) and SmolLM2-135M-Instruct
(width 576, unaligned fallback). For the 2048-wide Qwen2.5-Omni-3B Thinker, the native
32-token result and four EOS checks matched the [rc25 outputs](../bf16-gate/omni.json).
These checks cover correctness on those inputs. The full-model throughput
figures above apply to Qwen3-4B alone.

## Separate precision experiment

An [experimental patch](rounded.diff) to the previous single-term worker
rounds projection outputs, residual operands, short RMS results, rotary
inputs and outputs, scalar attention results and SwiGLU operands to
BF16. The residual sum is kept in FP32 until reused. This experiment
predates the normalization fusion and uses the original BF16 weights.
The four 384-question panel scores were 136, 166, 153 and 181, compared
with 137, 169, 155 and 180 for the previous experimental worker. Three
panels regressed. This patch is excluded from the release.

## Reproduction

From the repository root, use CUDA 13, the plugin build dependencies
and Python 3.11+ with tokenizers and numpy. Set BIN20 and BIN26 to
the corresponding absolute CLI paths and BF16 to the original model
directory. Use the same four panel files as [the preceding replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bf16-gate/replay.sh).
The replay writes fresh files in the current directory. The checker below
uses the archived data.

```sh
folder=replays/evidence/agent-mix/bf16-rounding
bash "$folder/replay.sh"
python3 replays/benchmarks/native_stock/check_packed_rms.py "$folder"
python3 -m tests.plugins.native_paged_attention
```
