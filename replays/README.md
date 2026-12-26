# MuxRT measurements

For the current BF16 text comparison, start with the [benchmark guide](../docs/benchmarks.md) and the [complete measurements](../docs/measurements.md). The reports below retain their original build settings.

Use the report matching your checkpoint and execution path. The five tests
below answer different questions. Each uses one RTX 5060 Ti.

| Question | Evidence | What it establishes |
|---|---|---|
| Did both graph frontends meet the local Hyperflare criteria? | [Qwen3.5-0.8B](evidence/graph-checkpoint/hyperflare-bf16/fused-release/) | One configuration passed after three rejected runs. The question panel was also used during selection. |
| How do the larger direct imports compare? | [Qwen3.5-2B and 4B](evidence/graph-checkpoint/hyperflare-bf16/direct-2b-4b/) | Both ran. Neither met every latency and answer-retention requirement. Services ran separately. |
| What did the extra GPU memory buy? | [Budgeted BF16 views](evidence/graph-checkpoint/hyperflare-bf16/resident-views/) | 2B and 4B passed every decode comparison. Long-input first response on 4B and answer retention still fell short. |
| Did the new SM120 plan change any answers? | [Three checkpoint regressions](evidence/graph-checkpoint/hyperflare-bf16/streaming-rows/) | All native tokens and scores were retained. The 2B and 4B peer losses remain. |
| What does sharing the vocabulary matrix save? | [Base and full storage](evidence/graph-checkpoint/hyperflare-bf16/tied-rows/) | Sampled full worker memory fell by 738 MiB on 2B and 898 MiB on 4B. All direct responses matched the earlier three-way imports. |
| Does export preserve the 2B results, and where does decode time go? | [Export and stage replay](evidence/graph-checkpoint/hyperflare-bf16/stage-replay/) | 2B outputs matched the direct run. GPU stream timings cover 2B and 4B. |
| Which other checkpoints were tried? | [Earlier eight-model matrix](evidence/graph-checkpoint/decoder-matrix/) | Candidate-build regression comparisons against vLLM. |

## Reproduce or investigate

Start with the [panel harness](benchmarks/decoder_panel/README.md) and the
[acceptance rules](../docs/requirements.md#hyperflare-基线验收). The report
directories contain captured results and, where available, recheck scripts.
A recheck validates stored outputs. A new benchmark also requires the matching
hardware, model files and input panel.

Historical measurements retain their original verdicts and environment.
Links to retired tooling use a Git revision that still contains the file.
Use [the current runtime guide](../docs/graph-runtime.md) for installation.
