# Batch session ownership

The machine scheduler reserves a turn for a batch. The instance runs the selected model implementation and returns one receipt. A terminal or rejected member frees its slot. An input boundary leaves the session live. Reversing the order of a terminal member and a waiting member used to change their next dispatch and the workspace reported by a model hook. The scheduler now applies all rows before publishing capacity. The Python worker closes finished states before sampling the survivors. The package continues to own its state representation, batching rules and forward code. [Scheduler regression](../../../../../src/platform/crates/dispatch/tests/admission.rs) · [Package regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/session_workspace_protocol.py)

## Scheduler cost

The release-mode CPU benchmark starts a fresh dispatcher per sample, reserves a full batch and times the call to settle the worker receipt. Queue construction, batch selection, device execution and client delivery are outside this timer. Each cell gives the pooled median of 84 timings across four pinned process starts per revision. Widths and queue depths were identical for each arm. The previous revision was 607e826. [Benchmark](../../../../benchmarks/scheduler_ticks/batch_receipts.rs) · [Raw nanosecond measurements](scheduler-receipts.json.gz)

| Batch width | Other queued requests | Previous (µs) | Current (µs) |
| ---: | ---: | ---: | ---: |
| 4 | 0 | 2.23 | 2.11 |
| 4 | 256 | 6.17 | 3.90 |
| 4 | 2,048 | 28.74 | 9.95 |
| 16 | 0 | 9.27 | 8.56 |
| 16 | 256 | 22.56 | 10.44 |
| 16 | 2,048 | 111.10 | 18.32 |
| 64 | 0 | 43.82 | 36.29 |
| 64 | 256 | 96.98 | 40.66 |
| 64 | 2,048 | 454.08 | 51.89 |

The public service benchmark submitted four 16-integer inputs behind a gated worker, with 400 measured batches per arm and CPU affinity. On CPU 13 the end-to-end medians were both 166.27 µs. Across CPUs 12–19 the medians were 331.25 and 251.87 µs. That difference includes scheduler wakeups and Python fixture time. The isolated receipt benchmark above measures the queue-scan change directly. [Timers and validated outputs](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/batch_inputs.py) · [Service samples](service-timings.json.gz)

A separate CPU replay loaded a real stage callable into a no-op cooperative model. Old and new controllers used their corresponding runtime sources. The previous/current/current/previous inter-tick service medians were 18.61, 18.04, 17.76 and 18.27 µs with 101 measured requests of 28 steps per start. [Stage replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/benchmark.py) · [Controller identities and test counts](builds.json)

## Package and device boundaries

| Workload | Verified behavior |
| --- | --- |
| External CUDA diffusion packages | The CLI, standalone SDK and service loaded the packed release from a minimal installation. Raising the available domain budget from 396 to 404 and then 420 MiB allowed denoising widths 1, 2 and 4. The maximum absolute error against the reference was below 1e-7 in all three runs. |
| Mixed valid and invalid CUDA rows | One invalid output failed in a four-row batch. The three healthy rows matched the reference, an independent stream resumed on the same worker and no session owner remained after completion. |
| Native CUDA package | The service and SDK ran a staged package, confirmed its selected provider and rejected the unsupported implementation. Service tests covered widths 1, 2 and 4. |
| Intel NPU graph package | Two resident models shared a 7 MiB test domain. The first returned its wide graph grant under pressure and later reacquired it. An invalid wide graph left the base model usable. Successful outputs matched the fixture. |
| Omni Thinker | One CUDA worker bound separate vision, audio and causal text providers, plus text attention and cooperative generation. Image, audio and combined inputs reproduced the reference output tokens. Two overlapping image and audio requests preserved their individual results. |

[CUDA and NPU receipts](hardware.json) · [Omni stages, results and paired timings](omni.json.gz)

## Frozen GPU workloads

Two independent starts ran generation, ASR, embedding and decision requests on one GPU. Their outputs, stage bindings and fixed grants matched the previous archive. All 12 audio deadlines of 120 ms were met. Pooled ASR P95 changed from 37.28 to 38.08 ms, embedding from 11.98 to 11.42 ms, decision from 12.32 to 11.73 ms and generation from 372.11 to 372.80 ms. The final start reached none of five historical records across 320 matched prior starts. [Four-task receipts](mixed.json.gz) · [Pooled timings](mixed-summary.json) · [Historical records](mixed-history.json)

All 388 sequences on the 0.8B, 4B and 8B short and long generation panels matched their frozen references. None of the 12 decode and end-to-end throughput measurements reached the corresponding historical maximum. The largest difference was 0.142% on 4B short end-to-end throughput. Each panel has one independent service start for this comparison. [Rates, matched counts and record sources](language.json)
