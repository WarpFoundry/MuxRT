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
