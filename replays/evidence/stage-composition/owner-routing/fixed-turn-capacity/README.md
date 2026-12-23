# Fixed memory and cooperative turn budgets

The machine controller used to exclude a cold fixed replica from its immediate yield decision, then include it when estimating the same request's cost and the time it could lend to other workers. Both decisions now check the replica's peak against the capacity left by live fixed grants in every physical memory domain. A resident worker retains its grant between turns. The forecast reads current reservations when it needs to assess a cold fixed route. Actual admission still checks live device headroom. Packages receive their usual step budget and choose how many units to execute before the next safe point.

## Handoff across two devices

The regression uses one occupied CUDA queue and one occupied CPU queue. An urgent request can use either a cold GPU replica or the CPU worker. Two GPU grants of 1,024 MiB would need 2,048 MiB of configured capacity. At 2,047 MiB the feasible route is the CPU after its occupied worker yields. The GPU worker reports its work units from real tensor operations. The original controller made it finish nine units in nine turns. The fixed controller finished them in two turns, first the gated unit and then the remaining eight. The CPU and GPU returned the expected results; the resident GPU worker retained its 1,024 MiB reservation, including 768 MiB of physically backed pool memory. The cold replica stayed unloaded. The gates control turn order, so this measures dispatch count rather than elapsed-time acceleration. [Hardware receipts](fixed-turns.json) · [Public service replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/fixed_turn_budget.py)

The Rust tests put the same request at and one MiB below the exact capacity boundary. At the boundary the background budget drops to zero. A one-MiB shortfall in either GPU memory or shared host memory lets the worker retain its 80 ms slice. A second test puts a fast, oversized replica and a slow, admissible replica on the same queue. Only the latter contributes to the cost estimate and the foreground actually runs there. [Dispatcher regressions](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Request selection cost

The dispatcher tests the requested model, task and input against the plan before looking up per-instance blockers and device state. The dispatcher evaluates current device state, blockers and memory for each surviving route. The selector uses model and task fields supplied by the deployment. The CPU benchmark used an active worker, a timed peer naming a logical model, and 4, 128 or 512 candidate plans. The peer can use any compatible plan. Measurements alternate in A–B–B–A order on CPU 14, with 100 warmups and 5,000 timed calls per run. The figures below average the two process means per arm. [All samples, including backlog and bound requests](scheduler.json) · [Benchmark source](../../../../benchmarks/scheduler_ticks/deadline_routes.rs)

| Catalog plans | Previous budget calculation, µs | Final budget calculation, µs |
| ---: | ---: | ---: |
| 4 | 0.274 | 0.247 |
| 128 | 2.232 | 0.960 |
| 512 | 8.959 | 4.077 |

With an explicit plan ID at 512 plans the same operation took 0.306 and 0.318 µs. With a bound session it took 0.104 µs in both arms to three decimals. The catalog-size improvement applies to selection by model name.

## Model replay

The final service ran four releases together at the original arrivals, worker affinity, stage bindings and fixed grants. Each arm includes two service starts and 12 requests per role in A–B–B–A order. P95 is the largest observation at this sample size. All speech responses met the 120 ms target; both arms preserved the frozen output, cancellation and reservation checks.

| Four-model workload | Previous | Final |
| --- | ---: | ---: |
| ASR P95, ms | 37.69 | 34.77 |
| Generation P95, ms | 370.49 | 370.89 |
| Embedding P95, ms | 12.61 | 13.40 |
| Decision P95, ms | 12.92 | 13.77 |
| Active generation, tok/s | 362.39 | 361.44 |

These four workers were already resident, so the cold-replica regression is a separate workload. The slowest final decision waited through 7.29 ms of generation prefill and 2.59 ms of embedding. Neither final start met any of the five prior individual service records. [Final crossover](release-mixed-summary.json) · [Arrival traces](release-mixed.json.gz) · [Historical comparisons by start](mixed-history.json) · [Intermediate budget-only crossover](budget-mixed-summary.json) · [Intermediate traces](budget-mixed.json.gz)

On Intel NPU the service reused a wider graph, reclaimed 1 MiB of shared host memory, regranted the width and kept the base model running after a failed wider graph load. The final Omni Thinker activation bound audio, vision and text to the frozen providers. Image, audio and joint requests reproduced their reference token IDs, including the independent sessions in the overlap test. The opaque fallback ran through the service command and offline SDK. Eight Python tests covered activation replacement and stage imports. [Intel NPU receipts](npu.json) · [Omni outputs and bindings](omni.json) · [Activation tests](activation-tests.txt) · [Fallback replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/local_stage_placement.py)

Three service replays delivered a deliberately late reply from a timed-out worker during an ordinary tick, a combined open and tick, and a streaming append. The replacement served the reused request ID and the following request from its own channel. [Replacement replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/delayed_worker_reply.py)

All 388 frozen language requests on Qwen 0.8B, 4B and 8B reproduced the reference token IDs. The six panels used the original short and long limits, worker affinity, stage bindings and fixed grants. The final twelve rates were 0.022% to 0.479% below their individual previous highs. The comparison includes the intermediate budget-only run. Both final mixed starts also missed all five records across 263 eligible prior starts. The final build passed 191 Rust workspace tests and 21 minimal-feature tests. [Final language rates](release-language.json) · [Final traces and worker receipts](language) · [Intermediate language rates](budget-language.json) · [Intermediate traces](budget-traces) · [Controller identities](builds.json)
