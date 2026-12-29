# Precision boundary trial on RTX 5060 Ti

This experiment is excluded from the default worker. The same
[512-row plan](../placement-trials/broad-plan.json), pinned nine shards,
activation types and input IDs were used for both runs. The change
concerns intermediate arithmetic only.

The [serialized records](../graph-precision.json) show repeated router,
quantization, GEMM and sum calls. The sum kernel name includes BF16,
BF16, FP32 and I32 pointer types. These names cannot establish every
rounding operation or the graph selected for a given request. We used
the following local reference sources at Hyperflare Recipes revision
`00a856af7f1e320bfe35762a10afe9957304b3cc` to propose a single
experimental configuration.

* [Routing scratch](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/moe.py#L240)
  motivated retaining FP32 normalized coefficients after BF16 ranking.
* [Shared expert](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/moe.py#L286)
  and [residual combination](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/hyperconnection_combine.py#L65)
  suggested BF16 expert outputs and shared gating, followed by FP32
  fused multiply-add for residual injection.
* [Embedding lookup gate](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/recipes/qwen38/ple.py#L263)
  suggested BF16 boundaries around dot reduction, scaling and square root.

The candidate passed [local expert checks](prec-experts.json) against an
updated scalar reference with the original error limit and [stream
recomputation](prec-stream.json). These checks cannot establish agreement
with Flare. Jointly changing several operations also prevents causal
attribution to any one of them.

## Frozen panel results

| Panel | Correct before → after | Previously correct lost | Newly correct | Misses among correct Flare raw winners before → after |
|---|---:|---:|---:|---:|
| [Development](development.json) | 246 → 235 | 26 | 15 | 18 → 26 |
| [Holdout](holdout.json) | 247 → 247 | 22 | 22 | 19 → 16 |

The candidate recovered 21 of the 37 reference-correct items previously
missed, but lost another 26. Neither worker missed a correct raw winner
in a tied first place. The [signed service](../flare-local/) produced
sampled responses, so this diagnostic cannot prove matched greedy
accuracy. The candidate lost 48 previously correct answers across the
two panels. It was rejected without timing or promotion.

## Reproduction

From a clean MuxRT checkout of `6b79f791`, apply the [candidate
patch](candidate.patch.gz) at the repository root with `gzip -dc PATH |
git apply`. Use the [native build and import steps](../batched-prefill/#reproduction)
with the wide plan and recheck the [source hashes](../device-routing/verified.txt).
Run the [question scripts](../../../benchmarks/decoder_panel/questions/)
on both complete panels and invoke `compare-flare-probes.sh` with each
panel, the original probe, the previous wide-worker responses and the
candidate responses. Only hashes, aggregates and process observations
are published. The offline `bash check.sh` reconciles these transition
counts and the previous results without access to raw answers.
