# Register-tiled BF16 projections

The Linux rc24 tarball built with 51b4f26b has SHA-256
`ab7f9b9f5dbe139984e9de2060b6ed9bce3a56c5f9f96736448250e47abcd69f`.
The native dense plugin keeps BF16 projection weights and the two-term
activation correction. Attention, KV storage and scheduling are unchanged
from rc23. This also covers BF16 exceptions in a channel W8 checkpoint.

## Kernel comparison

The old implementation assigned 64 tokens and 64 output channels to
each block. It staged the accumulated FP32 tile in shared memory before
writing it out. The replacement handles 32 tokens and 64 channels,
alternates between two shared buffers, distributes eight-value vectors
across shared banks with XOR and writes results directly from registers.
The high and correction terms retain the previous accumulation order.
The BF16 and channel-W8 paths share matrix load and multiply instructions.

Run `bash replays/evidence/agent-mix/bf16-tile/bench.sh` from the
repository root with CUDA 13. The script extracts the old kernel from
51c037aa and compiles both in one executable. Four Qwen3-4B projection
sizes, seven lengths from 17 to 245, two correction modes and both
residual modes give 112 cases. Each timing covers 35 launches after four
warmups using CUDA events. Residual cases repeatedly add to an identical
initial value in each implementation. The harness checks every output
and unused tail byte for equality. This microbenchmark excludes splitting
the activation and runs the old kernel first.

All [112 cases](kernels.csv) matched bitwise on RTX 5060 Ti. Median
old/new kernel time was 1.51 with correction and 1.33 without.
The speed ratio is hardware and shape dependent.

## Model measurements

The [original BF16 replay](../bfprobe/README.md) supplies both controls.
The release uses the same files and fixed 16 prompts with one active
request, no prefix reuse and 64 greedy outputs. Each of three passes
must match all 1,024 prior output IDs. The table reports median passes.
Native and vLLM internal timestamps use different engine boundaries.
The baseline comes from the earlier run on the same card.

| Qwen3-4B BF16 | First ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| rc22 | 90.12 | 1,588 | 49.47 | 46.90 |
| rc24 | 59.64 | 2,399 | 49.46 | 47.97 |
| vLLM 0.35.0 | 34.53 | 4,143 | 48.62 | 48.09 |

Compared with the previous release path, rc24 improved prompt throughput
by 51.10%. Decode changed by -0.04%. The release still trails vLLM
in prompt and wall output throughput on this workload.

A separate experiment applied the new kernel to the [fast BF16 KV
worker](../decode/README.md) with original BF16 weights, a single BF16
term in projection prefill, final-layer trimming and lossless vocabulary
reads. It reached 35.47 ms, 4,034 prompt tokens/s, 50.33 decode tokens/s
and 49.70 wall output tokens/s. Its prompt rate still trailed vLLM by
2.63% and three of sixteen continuations differed from the corrected
control. No quality equivalence is established. It is excluded from rc24.

On the [sensitivity-selected checkpoint](../sensitivity/README.md)
only five projection matrices use this BF16 path. All 1,536 first-token
predictions and all 16 continuations matched rc23. Independent client
measurements took 59.05 ms for one token versus 59.24 ms previously.
This is a small difference. The second plain panel remains at 154/384
versus 155/384 on original BF16.

## Reproduction

From a clean repository root supply the four panel files used by the
[previous mixed replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bfprobe/replay.sh) plus absolute paths BIN20,
BIN24, BF16 and MIX for the two CLI versions, the original model and
the sensitivity-selected mixed model. Run
`bash replays/evidence/agent-mix/bf16-tile/replay.sh` with CUDA 13 and
the plugin build prerequisites. The [CPU checker](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_bf16_tile.py)
verifies the archived configurations, prior outputs, question digests,
trial timings and kernel cases. Run it with
`python3 replays/benchmarks/native_stock/check_bf16_tile.py replays/evidence/agent-mix/bf16-tile`.
