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

## Phase and client timing on the fitted artifact

One active request, two 1,024-token KV slots and no prefix reuse.
The 16 prompts have 58–207 input tokens each and 64 greedy outputs.
Each phase trial counts input tokens up to the first output, including
sampling. It counts 63 subsequent token intervals for decode. Native
timestamps are relative to service acceptance while external timestamps
use engine submission and per-token events. The three-trial medians
are useful for phase attribution but have different boundaries.

| Direct | First ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Fitted native | 32.10 | 4,457 | 88.41 | 85.80 |
| Same files, vLLM | 34.13 | 4,191 | 85.14 | 82.65 |

The [paired client protocol](../fused-input/README.md) times the same
JSON request and response boundaries. Each engine starts twice in
vLLM, native, native, vLLM order with two passes per process. The
one-token and 64-token requests alternate by prompt and pass. Their
difference estimates decode cost and includes host overhead.

| Four-pass median | First ms | Prompt tokens/s | Estimated decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Fitted native | 32.69 | 4,376 | 88.33 | 85.80 |
| Same files, vLLM | 34.05 | 4,202 | 85.13 | 82.67 |
| Throughput gain | | 4.15% | 3.76% | 3.78% |

The [per-input medians](rates.json) show faster decode on all 16 inputs
in both protocols. First-token latency was worse at 192 tokens in both
protocols and at 58 tokens for the paired client. These are aggregate
gains on one card under a single-request workload. No multi-user or
mixed-workload speedup is implied. The checker compares each engine
with its own earlier continuations because FP16 execution can yield
different token IDs across engines.

Run `python3 replays/benchmarks/native_stock/check_half_rates.py replays/evidence/agent-mix/half`
for the CPU audit. It requires strict gains on both rates to report
a faster comparison. Internal precision differences and the independent
quality test remain separate checks.

## Independent questions

Commit 5ef3cf5c froze [384 more question IDs and input digests](held-labels.json.gz)
before either engine answered them. The panel builder excludes all
previous IDs and takes the next 64 eligible questions per subject in
the same deterministic order. These are new questions from the same
dataset and six subjects. Both templates have identical IDs and labels.
No model, arithmetic or sampling changes were made between panels.

The two engines using the fitted artifact agreed on all 768 first-token
predictions here. Both returned 107 invalid answers on the plain template
and one on the prefixed template. The BF16 control used the same original
BF16 model and the installed rc22 worker. Each template has a separate
floor, the larger of the BF16 and same-artifact vLLM counts.

| Holdout | Plain /384 | Prefixed /384 |
| --- | ---: | ---: |
| Original BF16, rc22 | 155 | 180 |
| Fitted W8, native FP16 experiment | 148 | 183 |
| Same fitted W8, vLLM FP16 | 148 | 183 |

The [combined audit](held.json) fails the plain floor. Four previously
correct answers became invalid and three became incorrect letters.
No previously missed plain answers became correct. On the prefixed panel
four wrong answers became correct and one correct answer became wrong.
These are separate gates. The latter gain cannot offset the former loss.
Agreement with the same-artifact engine isolates a shared regression
against BF16 but does not separate quantization from activation precision.
Future variants need a fresh independent confirmation set if these results
inform their design.

For reproduction also export BIN22 and DATA (the original test Parquet)
before running replay.sh. The panel builder needs PyArrow and tokenizers.
The second panel uses zero timed passes, one warmup and 384 single-token
requests per process. Audit the archive with
`python3 replays/benchmarks/native_stock/check_half_holdout.py replays/evidence/agent-mix/half`.
