# BF16 candidate scores and partial prefill projections

The 384 questions use only the first token. Later decode cannot cause
these losses. We tested whether the final BF16 rounding or projection
order can account for a change at the first token. The reference set is
the union of correct answers from the [original](../direct-2b-4b/) and
[rebuilt](../rebuilt-cores/) Hyperflare runs. This is a development set.

## Results

| Qwen3.5 | Default correct | Missed reference answers | BF16 ties across all questions | Recoverable misses by FP64 ranking | Previously correct lost by FP64 ranking |
|---|---:|---:|---:|---:|---:|
| [2B](2.json) | 131 | 3 | 22 | 1 | 2 |
| [4B](4.json) | 185 | 4 | 21 | 2 | 1 |

All seven missed answers were second in the BF16 ranking. Four remained
below the best candidate before BF16 rounding. All 21 winner changes
with FP64 ranking occurred on tied BF16 scores. Selecting by these
unrounded scores would introduce new errors on both sizes.

| Qwen3.5 | Matrix-tail correct | Changed choices | Previously correct lost | Missed reference answers |
|---|---:|---:|---:|---:|
| 2B | 130 | 11 | 4 | 4 |
| 4B | 189 | 10 | 0 | 2 |

The candidate recovered two missed answers on each size. On 4B the two
remaining misses were 11095 and 10802. On 2B three of the four newly
lost answers were correct in at least one reference run. Neither change
satisfies retention. The default worker arithmetic stays unchanged.

## Method

On 24 December 2026 we used an RTX 5060 Ti and the a61f45d6 host.
Build the hybrid worker from e71d8f01 with the rank reference change,
CUDA 13, cuBLAS, MUXRT_HYBRID_ARCH=sm_120 and
NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_RANKS. Use the default prefill build.
Install the worker in a disposable runtime and run the [rank diagnostic](../../../../benchmarks/decoder_panel/README.md#untimed-top-score-diagnostics)
with the original BF16 checkpoints, 1024 context, one session and greedy
top-1. Pass --context-tokens 1024 --max-sessions 1 to the import in
quality.sh. Use --scores and fresh rank and reference paths for each size.

Each request saves the 16 highest BF16 logits and an independent FP64
dot product for each of those same rows, using the final BF16 normalized
activation and the original weights. The latter cannot recover errors
in the hidden state. It does not check the rest of the vocabulary.
The rank-only and reference-enabled captures returned identical ranks,
tokens and log probabilities in both orders. Captures are untimed.

For the separate candidate apply variant.diff.gz to e71d8f01 and rebuild
without the capture flag. Use the same quality procedure. During multi-token
prefill, incomplete projection tiles use the same matrix reduction as full
tiles. The classifier and decode path keep their original reduction.
This isolated experiment has no deployment selector.

Run `bash recheck.sh` here to compare the recorded ranks with the
[uninstrumented worker](../tied-allocation/) and regenerate the two
reports. In the reports, gap is the BF16 maximum minus the answer logit,
margin is the corresponding FP64 difference within the shortlist, and
alternate indicates the separate matrix-tail run.
