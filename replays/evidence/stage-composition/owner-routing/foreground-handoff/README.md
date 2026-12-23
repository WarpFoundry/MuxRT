# Foreground handoff under a queued backlog

The dispatcher already records the request that owns a single running turn. It now consults that owner directly when a higher-priority request competes for the device. An arrival still has to outrank every in-flight row of a batch. The running package continues to choose its safe boundary. [Selection](../../../../../src/platform/crates/dispatch/src/queue/deadlines.rs) · [Deadline and batch regression](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Dispatcher cost

Two controllers each performed 5,000 handoff selections after 100 warmups per case. The process starts ran in control/current/current/control order on CPU 12. Both models shared a queue and the foreground could open a session. The benchmark measures owner selection through the public dispatcher using plans with unrestricted session counts. Enforcing a finite session cap has a separate admission cost. Values are medians across starts in nanoseconds.

| Queued background requests | Control ns | Current ns |
| ---: | ---: | ---: |
| 0 | 137.8 | 132.6 |
| 64 | 280.2 | 160.7 |
| 512 | 1368.3 | 180.9 |

Run `cargo bench --locked -p dispatch --bench deadline_routes`. A socket regression also covers a real service handing off to a same-queue arrival, an independent route, and a streamed input competing with a hard deadline. The full Rust workspace passed 185 tests and the SDK-only configuration passed 20. [Benchmark](../../../../benchmarks/scheduler_ticks/deadline_routes.rs) · [Raw process measurements](cpu.json) · [Service regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/arrival_yield.py)

## First prefill turn following idle time

The GPU was an RTX 5060 Ti. Four separate worker processes loaded the same stage-bound Qwen3.5-0.8B package and the same 93-token input. Each kept an urgent yield hint asserted and used the fixed deployment's CUDA async allocator. Each of ten pairs per start ran after a configured quiet interval and then immediately again. The timer spans opening the request through the worker's synchronized handoff after one layer. Reading back the hidden state for exact comparison occurs outside each timer. The zero-interval control still executes the host sleep call. GPU tests ran serially. No clock or power setting was changed. These timings include CPU and device activity and do not isolate a hardware clock transition.

| Gap ms and start | After gap open ms | After gap first layer turn ms | After gap total ms | Immediate total ms |
| --- | ---: | ---: | ---: | ---: |
| 0-1 | 0.045 | 0.998 | 1.043 | 1.018 |
| 1600-1 | 0.597 | 4.949 | 5.569 | 1.752 |
| 1600-2 | 0.658 | 5.264 | 5.922 | 1.821 |
| 0-2 | 0.045 | 0.986 | 1.031 | 1.024 |

Each column is a median over ten observations. Every first boundary and hidden tensor matched the warmed reference in its own process. Reproduce with the qualified interactive position-table package, the optional model worker, and `--idle-ms 1600 --repeats 10` or `--idle-ms 0 --repeats 10`. The [measurement driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/prefill_first_turn.py) takes the package path, [frozen reference](../../../stage-composition/08b-short.jsonl.gz) and output path. [Paired samples](quiet-intervals.json.gz)

## Shared GPU service and other devices

The two executables ran in control/current/current/control order. Each service start verified six coincident arrivals for each of four roles against isolated inference, with the same model revisions, stage bindings, worker affinity, fixed grants and workload. All 24 speech arrivals met their 120 ms target. The P95 per arm is the maximum over twelve requests. The per-metric archived bests come from 185 matching previous starts. The current starts individually reached 1/5 and 0/5 records. Host owner selection and model handoff timing have independent tests above. Arrival order and device activity also varied between service runs.

| Build | Active generation tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 363.32 | 38.48 | 373.95 | 14.29 | 13.06 |
| current | 362.95 | 36.02 | 371.61 | 10.72 | 8.88 |
| Prior best per metric | 366.54 | 29.23 | 364.82 | 6.26 | 4.58 |

[Raw service traces](mixed.json.gz) · [Tail attribution, binaries and historical references](mixed-report.json)

Six language panels for 0.8B, 4B and 8B reproduced all 388 frozen outputs and reached 0/12 throughput highs. Each panel records the measured controller, worker activation, affinity, fixed grant and trace hash. The Omni worker reproduced image, audio and combined responses and interleaved two independent sessions. The Intel NPU reproduced the three-step SDK and service outputs under its 145 MiB host allocation. A second launch short of 45 MiB was denied and the resident peer retained its correct output. [Language comparison](language-report.json) · [Language receipts](language/) · [Omni outputs](omni.json.gz) · [NPU graphs and outputs](npu.json) · [NPU refusal](npu-denial.json)
