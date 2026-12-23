# Admission while a compute queue is occupied

The dispatcher estimates whether another resident replica can serve an ordinary request while a timed peer runs on its preferred queue. It now reads the physical headroom and aggregates the grant ledger for this comparison only when there is an eligible alternate. Route checks consult outstanding startup samples before looking up the resident exemption. Capacity rules, deadlines and fixed grants are the same. Both changes are in machine control. Models supply safe points and execute their selected stages within their own workers.

## Scheduler cost

An occupied queue holds one active request while a pinned peer and an unpinned request wait. The fixture uses 4, 64 or 256 resident plans and one or three compatible replicas on the same queue. A host run warms 100 polls, averages the next 10,000 polls and drains both requests. Two independent crossover blocks used CPU 15. In the one-replica timed case with 256 residents, the first change took the median of the two run averages from 12.28 to 7.99 µs. In the second block, the full change took it from 12.26 to 6.28 µs. These are host polls, measured without device execution. [All host samples](busy-admission.json.gz) · [Fixture](../../../../benchmarks/scheduler_ticks/busy_admission.rs)

## Concurrent CUDA service

Two service starts per controller alternated in candidate, control, control, candidate order. The four roles shared one GPU with identical plans, stage bindings, placement and per-instance grants. Each role submitted six requests per start. Every comparison verified transcripts, generated tokens, decisions, embedding vectors and cancellation. Max embedding difference was zero. Latency is scheduled arrival to completion. With six requests the P95 is the slowest request in that start. Generation throughput uses active generation time. The previous best for each column comes independently from 169 distinct matched archived starts. [All starts, including intermediate and exploratory arms](mixed.json.gz) · [Individual records and decision queue overlap](mixed-history.json)

| Start | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| final-a | 31.40 | 366.62 | 13.48 | 9.08 | 361.21 |
| control-c | 37.57 | 371.70 | 15.11 | 10.86 | 363.02 |
| control-d | 33.31 | 368.95 | 10.73 | 10.60 | 362.15 |
| final-b | 40.89 | 374.53 | 14.11 | 9.83 | 361.70 |
| Previous best | 29.23 | 364.82 | 6.26 | 4.58 | 366.54 |

## Frozen generation suites

The shipping controller and the original model packages reproduced all 388 frozen outputs. Startup checks covered model revision, stage selection, CPU affinity and the fixed grant. 1 of 12 rates reached their highest matched archived observation. Rates below are measured / historical tokens per second. [Trace and receipt for each panel](language) · [Full rates and sources](language-report.json)

| Release | Requests | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 366.92 / 367.15 | 351.66 / 352.00 |
| 08b-short | 48 | 372.66 / 373.29 | 336.47 / 337.13 |
| 4b-long | 64 | 124.72 / 124.72 | 119.62 / 119.61 |
| 4b-short | 42 | 250.09 / 250.16 | 219.22 / 219.46 |
| 8b-long | 64 | 111.85 / 112.27 | 105.04 / 105.42 |
| 8b-short | 42 | 217.58 / 217.95 | 188.23 / 188.59 |

## Model-owned prefill experiment

A separately identified 0.8B stage prepared the installed SDPA mask for the declared single-row length 93 once at activation. Instrumentation saw one creation during activation, none for two unrelated matching prompts, and one each for lengths 92 and 94. The installed implementation returned an implicit causal mask in all three shapes. Normal, early-stop, one-token, same-length, shorter and longer requests matched the whole-prefill control, including cached tensors at the end of prefill. An interrupted state was released. Original and candidate first-turn timings overlapped across the four starts. The service continues to use the original package by default. [First-turn timings, mask calls and state comparisons](prepared-prefill.json.gz) · [Experiment patch against the original release](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/replica-admission/prepared-prefill.patch.gz)

## Physical NPU

The selected denoising stage ran through the SDK and shared service. Its backing receipt confirms three resident graphs under a fixed 145 MiB shared host grant. A new instance presented with 100 MiB available reported a 45 MiB shortfall, and the resident peer returned its reference output. [SDK and service outputs](npu.json) · [Admission and peer survival](denial.json)

Run `cargo bench --offline --locked -p dispatch --bench busy_admission` for the host fixture. The hardware runs used the benchmark entry points in [decoder contention](../../../../benchmarks/decoder_contention) and [stage composition](../../../../benchmarks/stage_composition). The archived binary digests distinguish the previous, intermediate and final controllers. [Summary](summary.json)

## Factory and binder configuration ownership

A factory that consumes a nested stage selection during initialization now leaves the binder's selection intact. A binder that returns a different provider fails activation. This changes the startup path. The worker still calls already bound implementations during inference. [Worker implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/activation.py) · [Protocol regressions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/task_runner.py)

The subsequent run used controller `6cd502e2d1b298719438eee76d7b501d520cf87ab87f06b9fbbeba4f8e6af69d` with the worker change in `d085e1e`. It matched 388/388 responses on six sequential GPU service starts. 0/12 rates reached the previous matched high, including the preceding controller run. In a separate four-role start, ASR, generation, embedding and decision P95 were 39.07, 373.68, 12.12 and 12.06 ms. Active generation throughput was 360.14 tok/s. It reached 0/5 records across 179 earlier starts. All four roles matched their controls, and every fixed grant held. [Language rates](binding-ownership/language-report.json) · [Traces and activation receipts](binding-ownership/language) · [Mixed run](binding-ownership/mixed.json.gz) · [Mixed history](binding-ownership/mixed-history.json)

A model package with its own denoising code and weights ran from a minimal installation through the CLI, offline SDK and service. It continued from the materialized release after its source directory was removed. This fixture also verified that changing only package code changes the revision. A separate Omni Thinker worker bound audio, vision and text stages, matched the three 10-, 18- and 11-token reference outputs and preserved interleaved image and audio results. The Intel NPU reran three backed denoising graphs and returned the same SDK and service outputs. The Rust workspace passed 184 tests, the SDK-only build passed 20 tests, and the focused Python activation and provider suites passed 18 tests. [GPU package](binding-ownership/standalone-package.json) · [Omni](binding-ownership/omni.json.gz) · [NPU](binding-ownership/npu.json)
