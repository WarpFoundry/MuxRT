# BF16 SwiGLU and vocabulary traffic on RTX 5060 Ti

The Linux rc25 archive built at 3bce7805 has SHA-256
`2743bf3f5f4ba7c994de458225f3761aab21087f8540d81c6e5997d35ca85e84`.
Its dense CUDA decoder pairs 16 gate rows and 16 up rows per warp,
applies SwiGLU in registers and stores the packed input to the down
projection. This saves two launches per eligible layer. The original
FP32 gate buffer holds both BF16 terms, including tile padding. The
fused path requires aligned inputs and outputs, over 16 tokens and
BF16 weights throughout the MLP. Mixed gate/down pairs keep the
generic path. CUDA tests compare packed bits and the entire residual
buffer at 17, 31, 32, 33, 129, 511 and 512 rows for both precision modes.

Single-sequence runs keep the last 32 rows after final-layer KV writes.
Aligned vocabulary tables use the existing lossless encoding, including
tied embedding lookups. The mask costs four bytes per vocabulary row
(593.5 KiB for 151936 rows). Unsuitable blocks stay in BF16.
The plugin owns all three decisions. Scheduler and package protocols
are unchanged.

## Original Qwen3-4B BF16 checkpoint

One outstanding greedy request, two session slots, 1024 tokens per
session, no prefix reuse. Each trial runs 16 fixed prompts of 58 to 207
tokens and generates 64 tokens per prompt. The table uses medians of
three trials. Prompt rate divides all input tokens by total time to
first token. Decode rate uses the following 63 token intervals.
MuxRT measures from request acceptance to step completion. vLLM
measures from before add_request to the step returning each token.
The last column includes client pipe overhead.

| Worker | First token ms | Prompt tok/s | Decode tok/s | Wall tok/s |
|---|---:|---:|---:|---:|
| [rc24](../bf16-tile/README.md) | 59.643 | 2398.65 | 49.46 | 47.97 |
| rc25 | 58.179 | 2459.01 | 50.58 | 49.07 |
| vLLM 0.35.0 BF16 | 34.271 | 4174.44 | 48.62 | 48.10 |
| Experimental BF16 | 34.093 | 4196.29 | 50.30 | 49.72 |

rc25 retains the correction term and FP32 KV. It matched all 16 previous
continuations. Its prompt and decode rates rose 2.52% and 2.27% over
rc24. Prefill remains well behind vLLM.

The separate rc20-based experimental worker uses BF16 KV, tiled attention,
FP32 residuals and a single BF16 activation term for projections. Fusion
preserved its earlier 16 continuations, three of which differ from rc25.
Its internal prompt rate led vLLM by 0.52% and decode by 3.46%. The
first-token ranges overlap (34.004–34.146 versus 34.093–34.543 ms).
Comparing three-run medians per prompt, 11 of 16 first-token times and
all 16 decode times improved. The 184, 187 and 192 token prompts trailed
by roughly 8% in prompt rate. This small aggregate lead requires further
validation under other loads.

A follow-up [64-row probe](wide.diff) doubles tile height for QKV and
gate/up when at least four 32-row tiles are needed and the tile count
is even. This reuses each loaded weight across more tokens without
increasing padding. The three 184–192 token deficits narrowed to
3.51–4.32%. Overall median TTFT moved to 34.165 ms, with ten prompt
wins and all 16 continuations unchanged. This separate build has no
independent panel measurement and remains experimental.

## Hardware interpretation

The [card](../tiles/device.txt) has 32 MiB L2, 36 SMs and 100 KiB shared
memory per SM. A gate or up matrix alone spans 47.5 MiB. Combining both
within a warp saves intermediate stores and reloads. For 160 prompt rows,
eliminating the FP32 gate and up outputs, their reads and the standalone
SwiGLU output write and read saves 6 × 4 × 160 × 9728 requested bytes
per full layer. The final packed writes are common to both paths.

The [vocabulary encoding](../decode/README.md) covers 1,489,962 of
1,519,360 slots in the original tied embedding table. A single scan of
the seven dense projections per layer and the readout, masks included,
requires 36 × 2560 × (6144 + 4096 + 3 × 9728) × 2 + 777912320
− 1489962 × 128 + 607744 = 7,854,436,608 bytes per decode token.
At 50.58 tokens/s that is about 397 GB/s of logical weight reads,
close to the nominal 448 GB/s of this card. Cache effects, KV traffic,
activation traffic and transaction size are excluded from the estimate.
Measuring physical bandwidth would require hardware counters.

## Quality and timing checks

The split client run measures one-token and 64-token requests separately.
It reversed the first-token ranking. The experimental worker took
35.077 ms versus 34.516 ms for vLLM. Estimated decode throughput remained
higher at 50.39 versus 48.63 tokens/s. Both sets of continuations matched
their own internal runs.

Each column below covers 384 MMLU-Pro first-token questions. A and B are
two disjoint question sets, each asked in two formats. These four panels
have already been used during development. Unrecognized answer letters
count as misses, including 113 and 101 invalid outputs on the two plain
experimental panels. Broader claims require fresh questions and longer
generations.

| Worker | A plain | A prefix | B plain | B prefix |
|---|---:|---:|---:|---:|
| Original corrected BF16 and rc25 | 136 | 168 | 155 | 180 |
| vLLM BF16 | 138 | 168 | 155 | 181 |
| Experimental BF16 | 137 | 169 | 155 | 180 |

rc25 reproduced all 1,536 previous predictions exactly.
The experimental worker changed ten predictions from the original. It
missed the vLLM floor by one on A plain and B prefix. The acceptance
check requires each panel to reach both reference scores independently.

## Replay

Run from the repository root. Use the four panel files described in
[the mixed replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bfprobe/replay.sh), CUDA 13, the plugin build
prerequisites, Python 3.11+ with tokenizers and numpy, and absolute paths in BIN20, BIN25, BF16 and VLLM_PYTHON.
These point to the two CLI executables, original Qwen3-4B directory and
the vLLM Python environment. The script assembles experimental workers
in a temporary directory and writes new measurements in the current
directory. The CPU checker reads the archived measurements by default
when given the path below.

```sh
folder=replays/evidence/agent-mix/bf16-gate
bash "$folder/replay.sh"
python3 replays/benchmarks/native_stock/check_bf16_gate.py "$folder"
```

Append `--require-win fast` or `--require-win rc25` to the checker to
enforce both timing comparisons and all four accuracy floors. Both
checks should exit with failure for this archive.

## Shared decoder regression

The native Qwen2.5-Omni-3B run of `omni_bench.py` produced the
[same output](omni.json) on rc24 and rc25 for the fixed 32-token
audio/image request and the red, blue, speech and joint EOS checks.
This only compares the two native versions.
