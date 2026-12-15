# W8 precision and a second external artifact

These are isolated experiments on the [RTX 5060 Ti](../tiles/device.txt).
The installed rc22 plugin and the default BF16 checkpoint are unchanged.
The [previous worker](../decode/README.md) uses one BF16 input term,
BF16 KV storage and corrected attention. Two independent changes test
the effect of mantissa width at the same 16-bit storage cost.

* `proj` converts inputs to FP16 for the channel-W8 Tensor Core prefill,
  including the fused SwiGLU output. Eight-bit codes map exactly to
  FP16 by flipping the sign bit, adding the resulting unsigned byte
  to 1024 via the mantissa and subtracting 1152. The CUDA test checks
  all 65,536 pairs.
* `kv` uses FP16 for the KV pool, the current decode row and the
  operands of the corrected attention tile.
* `both` combines them. FP32 accumulation, residuals and scalar
  projection arithmetic remain in place. The vocabulary stays BF16.
  vLLM 0.35.0 loads the same W8 files with dtype float16, which can
  also cast unquantized tensors. Neither identical internal rounding
  nor FP16 range safety on arbitrary inputs is established.

## Weight reconstruction

The [channel fixture](../channel/README.md) rounded codes using the FP32
row maximum divided by 127, then stored the scale as BF16. The second
artifact came from a separate offline experiment. It used no question
text, labels or activations. For each row the external process tried
21 consecutive positive BF16 bit patterns from the stored scale minus
16 through plus 4. Each candidate rounded the original BF16 weights
times the FP32 reciprocal to nearest even and clipped to [-127,127].
It retained the first minimum of summed squared reconstruction errors
using FP32 SIMD reductions on the host CPU. This source of rounding
can affect reproduction on another compiler or CPU. MuxRT only loads
the finished artifact.

The [offline audit](weights.json) checks that non-projection tensors
are unchanged and records hashes of the source and both W8 models.
Across 252 matrices with 3,633,315,840 weights, squared error fell from
214.80035 to 201.07616 (6.39%). Model dimensions, tokenizer, index,
config, row-scale format and packed tensor sizes were unchanged.
A smaller weight error alone does not establish task accuracy.

## Quality controls

The [frozen panels](../channel/README.md) use the same 384 questions
twice with different assistant prefixes. Only the first generated token
counts. Invalid responses count as errors. The stronger score on each
panel among native BF16, the earlier vLLM BF16-activation baseline and
the same-artifact vLLM FP16 run sets the corresponding floor.
The first 16 single-token requests and 16 complete generations are
timing controls. This pass also included CPU artifact preparation
during some of the original-weight trials. Use isolated paired runs
for performance comparisons.

| Implementation | W8 artifact | Plain /384 | Prefixed /384 | Plain invalid |
| --- | --- | ---: | ---: | ---: |
| Earlier fast worker | Original | 135 | 167 | 123 |
| Projection FP16 | Original | 135 | 168 | 122 |
| Attention and KV FP16 | Original | 135 | 169 | 123 |
| Both FP16 | Original | 135 | 168 | 123 |
| vLLM FP16 | Original | 135 | 168 | 123 |
| Both FP16 | Fitted | 137 | 168 | 119 |
| vLLM FP16 | Fitted | 137 | 168 | 119 |

The original W8 artifact missed the plain floor for every native variant.
Both engines gained two plain answers with the fitted artifact. Their
plain predictions agreed exactly. They differed on one prefixed question
that both answered incorrectly. Against native BF16 the fitted worker
changed 13 plain and 14 prefixed predictions. The [audit](summary.json)
reports the per-panel floors, invalid answers and changed predictions.
This checks the first token only, with limited coverage and no general
non-inferiority claim.

## Replay

Follow the [shared setup](../channel/README.md) for panel.json and
prefix.json. Export BIN20 (rc20 executable), BF16 (source model), W8
(original W8 model), FIT (fitted W8 model) and VLLM (vLLM Python with
Torch and SafeTensors) as absolute paths. The two external model
directories must both be named Qwen3-4B. The weights are not distributed.
Use the archived hashes to verify which files are available.

From the repository root in a clean checkout run
`bash replays/evidence/agent-mix/half/replay.sh` to build temporary
workers and write the raw results in the current directory. CUDA 13 and
the native plugin build prerequisites are required. To verify the archived
results without the weights, run
`python3 replays/benchmarks/native_stock/check_half.py replays/evidence/agent-mix/half`.
