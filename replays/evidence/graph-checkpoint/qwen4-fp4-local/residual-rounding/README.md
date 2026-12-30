# Residual rounding and answer retention

This isolated arithmetic trial is excluded from the production worker.
The [earlier precision trial](../precision-boundaries/) changed routing,
expert outputs, residual injection and lookup gating together. Here the
only source change is inside the shared residual injection kernel, after
attention and after the expert layer.

[Hyperflare Recipes 00a856a](https://github.com/local-inference-lab/hyperflare-recipes/blob/00a856af7f1e320bfe35762a10afe9957304b3cc/hyperflare_recipes/components/hyperconnection_combine.py#L159)
uses an FP32 fused multiply-add in its 2048-wide combine path. The trial
keeps the BF16 input logit, update and stored state. It computes the
sigmoid scale in FP32 and rounds the sum once after the fused operation.
The control also rounds the sigmoid and scaled update to BF16. The
recipe motivates a test but does not establish the execution path of a
particular deployed graph.

## Method

Control [02745286](../tile-policy/) and the trial use the original
Qwen4-35B-A3B-FP4-Local shards, the same [A16 plan](../routed-batches/a16.json),
one RTX 5060 Ti, BF16 activations, FP8 KV and greedy one-token generation.
The [two stored Flare runs](../reference-repeat/) used the local
zero-draft deployment. They differed on 57 emitted IDs. Report each pass
separately and keep both the intersection and union of correct questions.
Agreement on a stable reference ID includes incorrect answers.

## Results

| Split | Control correct | Trial correct | Lost | Gained | Changed wrong to wrong |
|---|---:|---:|---:|---:|---:|
| Development | 245 | 241 | 19 | 15 | 23 |
| Holdout | 248 | 245 | 15 | 12 | 19 |
| Total | 493 | 486 | 34 | 27 | 42 |

Of 768 responses, 103 changed. The trial lost correct answers on both
panels. The original manifest passed before and after the trial. No
production change or speed comparison follows from this result.

| Correct Flare answers | Questions | Control misses | Trial misses |
|---|---:|---:|---:|
| First pass | 496 | 34 | 41 |
| Second pass | 491 | 30 | 32 |
| Both passes | 478 | 22 | 29 |
| Either pass | 509 | 42 | 44 |

Among the 478 questions answered correctly twice, the trial recovered
11 misses and introduced 18 new ones. Of the 711 stable reference IDs,
645 matched the control and 640 matched the trial. The [report](report.json)
retains the individual question IDs for both directions of each change.
This rules out adopting the tested residual change by itself. It does
not isolate the effect of the sigmoid rounding from the multiply-add.

## Reproduction

Apply the [trial patch](trial.patch.gz) in an isolated checkout of
02745286 with `gzip -dc PATH | git apply -`. Use the
[build and import procedure](../lookup-tiles/#reproduction) with the
A16 plan and [recorded builds](binaries.sha256). Run
`questions/run-q4.sh HOST DEPLOYMENT PANEL` from the decoder panel
directory for each frozen panel. Verify every ordered prompt ID vector
against the panel before reducing responses to question ID and token ID
pairs with `jq -s 'map([.id,.token_ids[0]])'`.

Run `bash check.sh` here to regenerate the report, cross-check the
control against both archived reference comparisons and test rejection
of missing, reordered, duplicated or invalid entries. To compare a
different replay with the same frozen control and references, run
`bash report.sh DIRECTORY` with questions.json and holdout.json in the
same pair format. This offline diagnostic cannot certify input identity
from answer pairs alone or substitute for a matched release run.
