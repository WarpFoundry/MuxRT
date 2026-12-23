# Fixed-budget mixed precision on Qwen3-4B

## External calibration

The [boundary experiment](../bfprobe/README.md) added 52,393,856 bytes
over the [fitted W8 model](../half/README.md). This is the cap on extra
tensor bytes for a second artifact. All models use the same source,
tokenizer and unquantized vocabulary. The engine only consumes finished
artifacts. The external offline selection used no evaluation questions,
answers, task scores or per-request hints.

The calibration used [16 short original requests](prompts.json), half
Chinese and half English, wrapped by the qk-norm chat template. For each
of 36 layers, perturb one operator group at a time by substituting
dequantized fitted W8 for the original BF16 weights. The four groups
in record order are Q/K/V, attention output, gate/up and down.
Run the remaining layers from the original input to that layer.
Measure KL divergence in nats from the original next-token distribution
to the perturbed one at each request's last real prompt token.

The external proxy used PyTorch on CUDA with FP16 matrix operands and
attention, FP32 residuals, normalization and rotary embedding. This
separates the storage perturbation from a change of compute precision.
The first pass used FP32 log-softmax and FP64 probability reductions.
Near-zero divergences can be slightly negative from rounding. The
[sensitivity records](sensitivity.json.gz) include each prompt separately.
For each group the extra file cost is the sum of rows times (columns
minus two) minus 16 bytes per matrix. This accounts for replacing
signed bytes, one BF16 scale per output row and two I64 dimensions.

An external 0/1 knapsack calculation maximized the sum of mean divergences
under the byte cap. The [selected names](chosen.json) restore five
matrices costing 51,095,472 bytes. The [full tensor check](tensors.json)
compared 887 other tensors with the W8 model and the five replacements
with the original source. The remaining budget cannot fit another group.
Layer numbers start at zero.

| Layer | Group | Mean divergence | Median | Selected with one prompt omitted |
| ---: | --- | ---: | ---: | ---: |
| 6 | Down | 0.0022784 | 0.0003252 | 16/16 |
| 19 | Q/K/V | 0.0002465 | 0.0000020 | 15/16 |
| 20 | Attention output | 0.0001651 | 0.0000062 | 15/16 |

The [omission records](omitted.json) use zero-based indices into the
144 measurements. Removing one prompt at a time retained the full
selection in 14 cases. The component scores omit interactions between
groups. Check the combined artifact independently.

## Combined artifact and service verification

Run all groups together on the same 16 calibration requests and use
FP64 log-softmax for this second distribution comparison. The [raw
records](combined.json) show zero argmax changes on each artifact.
The selected artifact reduced median divergence to 0.000124 from
0.000704 on the boundary selection. Mean divergence increased to
0.008773 from 0.006607. The 11th prompt accounted for 0.099 of the
selected artifact's total divergence of 0.140. These results limit
the value of summing single-group sensitivities.

Use the [mixed replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/agent-mix/bfprobe/replay.sh) with MIX pointing to this
checkpoint and the same four panel files and CLI versions. Preserve
the original BF16 traces in the boundary archive. The direct phase run
used three passes on one RTX 5060 Ti with one outstanding request, 16
prompts and 64 greedy tokens each. The FP16 experiment used the exact
worker from the boundary replay. The native and external traces measure
different engine events and arithmetic can differ.

| Engine | First ms | Prompt tokens/s | Decode tokens/s | Wall output tokens/s |
| --- | ---: | ---: | ---: | ---: |
| FP16 experiment | 32.86 | 4,354 | 87.32 | 84.72 |
| vLLM 0.35.0 FP16 | 34.04 | 4,203 | 84.29 | 81.85 |

The experiment led on both phase rates by about 3.6%. The separate
rc23 worker uses corrected BF16 operands and FP32 KV. It took 59.24 ms
to return one token in a separate client measurement.

| Worker | Plain | Prefix | Second plain | Second prefix |
| --- | ---: | ---: | ---: | ---: |
| Original BF16 | 136 | 168 | 155 | 180 |
| Boundary groups, FP16 experiment | 138 | 168 | 149 | 183 |
| Selected groups, FP16 experiment | 137 | 169 | 154 | 182 |
| Selected groups, vLLM FP16 | 137 | 169 | 154 | 181 |
| Selected groups, rc23 | 137 | 169 | 154 | 183 |

Each column scores 384 first tokens. Native and external FP16 predictions
differed once across 1,536 requests. The selected worker gained five
answers over the boundary worker on the second plain panel but still
missed the original BF16 floor by one. The second prefix panel also
trails the earlier fitted W8 count by one. Neither panel is a new
independent holdout. Do not infer general accuracy equivalence.

Run the CPU audit with
`python3 replays/benchmarks/native_stock/check_sensitivity.py replays/evidence/agent-mix/sensitivity`.
It checks the archived group measurements, costs, omission counts,
worker identities, phase records and labels. It does not regenerate
the external weights or search for groups. The [summary](summary.json)
includes invalid answers and changed predictions.
