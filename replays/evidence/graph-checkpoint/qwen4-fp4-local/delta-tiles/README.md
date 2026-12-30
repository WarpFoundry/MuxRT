# Chunked gated delta prefill on RTX 5060 Ti

Keep sequential recurrence. The experimental build reduced the cost
of recurrent layers but lost 18 correct answers and gained 13 on the
384 development prompts. Its answers agreed less often with both
[Flare passes](../gb206-replay/). The holdout was excluded.

| Metric | Control | Chunked |
|---|---:|---:|
| Correct answers | 245 | 240 |
| Matches with Flare pass 1 | 336 | 331 |
| Matches with Flare pass 2 | 341 | 329 |
| Misses among questions Flare answered correctly twice | 9 | 14 |

## Execution and numerical checks

All 15 measured prefill windows in the original independent GB206
trace contain 30 launches each of the delta prefill prologue, prepare
and recurrence kernels. See [trace.sh](trace.sh) and [counts](reference.tsv).
The pinned [tile preparation](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/sequence/gdn_prefill/reference.py#L88-L139)
and [state transition](https://github.com/local-inference-lab/flashinfer/blob/f7d94d256ffcce886995a69cebf6f21635c48b4e/flashinfer/experimental/b12x/sequence/_shared/delta_prefill/reference.py#L128-L160)
motivate the experiment. The symbols alone cannot prove exact arithmetic
in the running Flare build.

The experimental MuxRT worker prepares 16 causal rows at a time.
It solves feedback within each tile by inverting the unit triangular
matrix, then updates disjoint strips of a persistent FP32 state using
BF16 matrix operands. Prepared tiles reuse the projection scratch
after convolution. Single-token decode retains sequential recurrence.
The model, scales, placement, KV policy and memory grant stay fixed.

[Device tests](check-tile.cu) cover 16 lengths from 1 to 128 on the
same generated inputs and nonzero initial state. Every prefix matched
the corresponding portion of a 128-row run. When split at 16-row
boundaries the tiled kernel reproduced output and state bit for bit.
A guard row after each request remained untouched. [Results](check.tsv)
list length and relative L2 differences from sequential recurrence for
output and state. Alignment at a tile boundary does not establish
equivalence for arbitrary splits or single-token decoding.

## GPU measurements

One traced request per length and MuxRT build. Numbers are sums of
kernel durations in milliseconds. The experimental recurrence includes
preparation, state update and output gating. The Flare column is the
median of five earlier sums covering only the three delta prefill kernels.
It excludes the separate gated normalization kernel. Kernel boundaries
and generated IDs differ. This is a diagnostic comparison.

| Input tokens | MuxRT recurrence, control / trial | MuxRT all kernels, control / trial | Flare delta kernels |
|---:|---:|---:|---:|
| 16 | 0.95 / 0.57 | 41.21 / 40.89 | 0.35 |
| 128 | 7.93 / 2.16 | 209.98 / 203.87 | 0.89 |
| 512 | 31.88 / 8.68 | 834.60 / 810.55 | 2.70 |

## Comparing reported scores

Each MuxRT build received 23 distinct inputs once. [Score comparisons](scores.json)
pair each output with every earlier [Flare repeat](../reference-lengths/).
Overlap is the mean number of shared top-five token IDs. Error is the mean
absolute difference between the reported maximum log probabilities,
even when the winning IDs differ. The repeated requests are correlated.

| Inputs | Matches, control / trial | Overlap, control / trial | Error, control / trial |
|---|---:|---:|---:|
| 19 prefixes × 12 repeats | 221 / 221 of 228 | 4.35 / 4.55 | 0.077 / 0.106 |
| 4 short misses × 24 repeats | 1 / 73 of 96 | 4.49 / 4.50 | 0.292 / 0.118 |

The four short prompts were selected because the control missed them.
The tiled build recovered questions 203, 4781 and 2464. Across all 78
prompts up to 128 tokens each build answered 48 correctly. Four gains
and four losses offset each other. The longer prompts account for the
net loss of five. Keep both strata in the [full report](panel.json).

## Reproduction

Run `bash build.sh NEW_PLUGIN_DIRECTORY` here with CUDA and nlohmann
headers available. This builds the experiment in a disposable checkout,
runs the device checks and verifies the worker digest. Use the
[paired scaling protocol](../packed-scale/) for the control, deployment
and CUPTI capture. Use the same preloaded plan and original nine shards
with both workers. Run `sample.sh HOST DEPLOYMENT DEVELOPMENT.json`
once for each and the decoder panel's `questions/run-q4.sh` for the
full development set. Check input IDs against the frozen panel before
extracting the answer pairs with `jq -s 'map([.id,.token_ids[0]])'`.
The source manifest passed before and after testing. GPU IDs are
normalized. Run `bash check.sh` for offline checks of trace totals,
predictions, score comparisons and negative controls.
