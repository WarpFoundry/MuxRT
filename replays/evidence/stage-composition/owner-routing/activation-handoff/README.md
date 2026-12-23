# Handoff during serial model startup

The instance reports the negotiated execution mode after its model has loaded. The service uses that receipt to reconsider waiting foreground requests. When the only choices are still starting, the dispatcher signals just the blocking owners shared by those choices. A sole viable route can still receive its hint immediately. An arrival-only scheduler has no guarantee of seeing a later LOAD receipt and retains immediate selection. The startup lock, fixed grants and package execution boundaries remain owned by their respective modules. [Dispatcher selection](../../../../../src/platform/crates/dispatch/src/queue/turn_routes.rs) · [Actor receipt handling](../../../../../src/platform/crates/host/src/service/events.rs)

## Foreground arrival with both replicas starting

Two synthetic device queues share the service's serial startup lock. Both models have outstanding launches at arrival. The harness lets the cooperative model finish loading first, then opens a gate before its first committed work unit. Each background unit deliberately takes 4 ms. The timer starts at gate release and stops at the foreground reply. Four fresh starts per arm and condition ran on CPUs 12–15. These fixtures isolate scheduling delay. [Gate ordering](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/terminal_handoff.py) · [Every observation](handoffs.json)

| Later owner | Previous median, ms | Current median, ms | Earlier owner work | Later owner work |
| --- | ---: | ---: | --- | --- |
| Indivisible forward | 33.52 | 5.06 | 8 previously, 1 + 7 in the current build | Completed in one call in both arms |
| Cooperative | 33.53 | 4.91 | 8 previously, 1 + 7 in the current build | 1 + 7 previously, 8 in the current build |

The standalone regression also exercises two tentative routes sharing one of three busy owners. Only their common owner gets an early hint. Completing both LOAD receipts for one route selects its two occupants. The preceding single-start and terminal-forward scenarios also passed. [Standalone checks](../../../../../src/platform/crates/dispatch/tests/admission.rs) · [Earlier service scenarios](older-scenarios.json)

## Four concurrent models on CUDA

The control and current service ran in A–B–B–A order with six coincident arrivals per role on each start. Both arms reproduced the frozen generation, partial and final speech outputs, decision, and embeddings under the same plans, stage bindings and four fixed grants. The pooled nearest-rank P95 is the maximum of twelve samples per role. The speech target was 120 ms. [Per-start and pooled results](mixed-summary.json) · [Original replays](mixed.json.gz)

| Metric | Previous | Current |
| --- | ---: | ---: |
| Asr P95, ms | 35.14 | 35.12 |
| Generation P95, ms | 370.96 | 369.57 |
| Embedding P95, ms | 12.32 | 11.87 |
| Decision P95, ms | 12.66 | 12.01 |
| Active generation, tokens/s | 360.79 | 364.70 |
| Speech deadline misses | 0 | 0 |

Across the twelve decision requests, 18.70 ms of queue time overlapped turns already running at acceptance. Another 7.54 ms overlapped turns dispatched after acceptance. The slowest client response spent 8.68 ms waiting for its first dispatch, including 5.81 ms already in flight and 2.77 ms dispatched later. The comparison uses each request's actual admission time on the service clock. Equal timestamps stay in a separate bucket. A later dispatch shows its order, while the queue policy, resource eligibility and package boundaries determine which alternative could have run. The last current start met 0/5 records across 326 comparable historical starts. [Queue ordering for every role and request](queue-order.json.gz) · [Historical records](mixed-history.json)

## Model and device qualification

Six short and long language panels for 0.8B, 4B and 8B models reproduced all 388 frozen requests. Each panel used a separate service start, matched the expected activation, and recorded the controller and trace digests. The current build met 0/12 archived rate records. Its largest relative shortfall was 0.345%. [Decode and end-to-end rates](language.json)

On the Intel NPU and CPU, the graph and ONNX predictions passed their established tolerances and the background work split into turns of one and seven. CUDA DDIM ran overlapping requests through its stage-bound worker and matched the baseline outputs and grant. The Omni Thinker matched its reference for image, audio and combined input. Two interleaved sessions also matched. [NPU and CPU](npu.json) · [DDIM batches](diffusion.json.gz) · [Omni stage execution](omni.json.gz)

A separate CUDA test crashed a worker and reused its request ID. The replacement kept its full fixed grant, returned 14 and served a follow-up request. Stopping it released all grants. A custom pruned INT8 4B release reproduced six chat outputs and the frozen next-token distribution. [Worker lifetimes](replacement.json) · [Pruned package](pruned.json.gz)

The Rust workspace passed 198 tests and the standalone SDK passed 11. The Python activation and plugin suites passed 27 tests, and the queue and historical report suites passed 5. [Build identities and checks](builds.json)

To reproduce the startup cases and queue ordering, run the following commands from the repository root.

```sh
python3 -m tests.scheduler.terminal_handoff /path/to/control --both-cooperative --previous
python3 -m tests.scheduler.terminal_handoff /path/to/current --both-cooperative
python3 -m tests.scheduler.terminal_handoff /path/to/current --concurrent-load
python3 -m replays.benchmarks.decoder_contention.queue_order current.1.json current.2.json --role decision
```
