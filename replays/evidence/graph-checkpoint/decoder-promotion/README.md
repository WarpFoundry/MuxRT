# Fixed and externally selected plans both rejected

On 2026-12-21 the installed BF16 decoder gate screened the earlier
[external strategy](../external-frontends/README.md) and an independent
fixed-plan replay. Both used the memory host and worker on one RTX 5060 Ti,
Qwen3-0.6B, identical audited checkpoint weights, config, ONNX export,
vLLM 0.35.0 reference settings, prompts and reference answers. The Torch
capture was migrated separately for each run, so its archive digests differ.
Each migrated example matched exactly and both frontends reproduced their
respective deployment identity. The [fixed plan](fixed-plan.json) digest
matches the seed in the earlier [trial receipt](../external-frontends/plan-choice.json).

| Plan | First-token ratios at 16 / 128 / 512 | Decode ratios | Peak MiB | Correct |
| --- | --- | --- | ---: | ---: |
| Fixed | 1.426 / 0.911 / 0.468 | 0.853 / 0.844 / 0.830 | 1506 | 86/384 |
| External | 1.665 / 0.438 / 0.216 | 0.853 / 0.845 / 0.826 | 1474 | 86/384 |
| Reference | 1 / 1 / 1 | 1 / 1 / 1 | 1842 | 87/384 |

Ratios use pooled medians against each run's own reference. The gate
also checks each launch order. All native predictions matched across
the two strategies and both formats on this panel. Both missed two
correct reference answers and gained one. Lower session reservations
did not ensure faster service. This comparison does not isolate the
cause of the common accuracy and decode deficits.

Use AxonMill 2e389e3 or a compatible build. From the MuxRT root, set
OPTIMIZER to the standalone executable and run

```sh
r=replays/evidence/graph-checkpoint
"$OPTIMIZER" promote-decoder-v1 --labels replays/evidence/agent-mix/channel/labels.json.gz \
  --candidate external "$r/external-frontends/answers.json" "$r/external-frontends/perf.json" \
  --candidate fixed "$r/decoder-promotion/answers.json" "$r/decoder-promotion/perf.json"
```

Expect exit 1 and [no selection](selection.json). Reproduce the
[fixed quality](answers.json) and [performance](perf.json) inputs with
the [two-frontend recipe](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#外部策略的双入口性能与质量对照)
omitting the three external strategy flags. The [single-trial gate](parity.json)
is retained for inspection. No deployment was promoted.
