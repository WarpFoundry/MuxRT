# Two-panel installation test on 24 December 2026

The [joint verdict](bundle/verdict.json) failed score repeatability.
The standard 5ea78f6a MuxRT 0.2.0 archives ran Qwen3.5-0.8B on one
RTX 5060 Ti with optional layer views off. AxonMill dcc2710 built both
imports. The 95 earlier captures apply only to the development questions.

| 384 questions each | Original BF16 | MuxRT | Hyperflare 0.7.8 | Lost vs either | Latency checks | Reference score drift |
|---|---:|---:|---:|---:|---:|---|
| [Development](bundle/paired/report.json) | 103 | 109 | 106 | 0 | 24/24 | 4896 in both processes |
| [Holdout](bundle/holdout/report.json) | 111 | 112 | 107 | 0 | 24/24 | 4743 with Torch Export |

Four independently started reference processes used the same verified
weights, executable, arguments and capacity, with persistent scheduler
costs disabled. Requests alternated between services. The 585- and
576-token inputs above changed reference log probabilities within a
process, while every greedy choice repeated. MuxRT repeated its choices
and scores. Direct loading matched both graph paths for 864 positions
per order per panel. Sampled peaks were 1,520 MiB for MuxRT and 1,658 MiB
for Hyperflare. The topology, continuation, 300 model lifecycle cycles,
1,152 window checks and 16 fragment cases passed.

## Reproduction

[Build the panels](../../../../benchmarks/decoder_panel/questions/)
and run `bash check.sh QUESTIONS_JSON HOLDOUT_JSON` here. This recomputes
the comparison from both traces and the historical answers, checks the
stored verdict and prints false with exit status 1. Earlier failures
without that output indicate invalid inputs or a broken replay.

For a new run follow the [installed decoder procedure](../../../../benchmarks/decoder_panel/README.md#test-installed-decoder-archives)
with --base-only, --fresh-peer, --checkpoint, --topology and --holdout.
Use the [development source](../greedy/source.json), [holdout source](held-source.json),
[history](bundle/history.sha256) relative to the parent directory and
the Qwen3.5-2B checkpoint for lifecycle testing. A temporary directory
was removed from resume.log. The final cross-panel timestamp check was
also applied during offline replay, including a negative test with reused
arrivals. No runtime or worker binary was replaced.
