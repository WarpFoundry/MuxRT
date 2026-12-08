# Session limits during foreground admission

The dispatcher charges a new session to its resident at dispatch and holds an incoming relocation slot at the destination. A cold plan can calculate its available slots from its limit and incoming transfers. For a resident plan, the scan stops when every available slot is occupied. After admission a task whose declared opening width is one can proceed directly to its existing tier selection or single-row execution. These decisions belong to the dispatcher. Package activation and worker execution use the existing protocol. [Session capacity](../../../../../src/platform/crates/dispatch/src/queue.rs) · [Batch selection](../../../../../src/platform/crates/dispatch/src/queue/batching.rs)

## Scheduling cost

A running worker occupies a queue shared with a cold foreground plan. Both plans have a two-session cap. The first timer measures selecting an owner to yield when the foreground arrives. The second measures checking whether the reserved single-row open can be widened. Each process measured 5,000 calls per case following 100 warmups on CPU 12. The table reports the median of two process means per binary, run in control/candidate/candidate/control order. These measurements cover host operations. [Raw samples including unlimited plans](dispatcher.json) · [Benchmark](../../../../benchmarks/scheduler_ticks/deadline_routes.rs)

| Waiting jobs | Handoff before, ns | Handoff after, ns | Batch check before, ns | Batch check after, ns |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 134.3 | 128.4 | 37.5 | 22.7 |
| 64 | 296.9 | 153.9 | 194.9 | 47.7 |
| 512 | 1429.1 | 177.4 | 1284.0 | 64.2 |

Reproduce with `taskset -c 12 cargo bench --locked -p dispatch --bench deadline_routes`. To compare with the old implementation, build the identical benchmark at commit `fcfe719` and at `6990ed2`.

## Arrival order

Generation and speech have priority 0. Decision and embedding have priority 8. On the previous release's two starts all three embedding turns dispatched during decision waits belonged to earlier arrivals. Their leads were 48, 1,089 and 8 microseconds. The term *arrival* here means acceptance on the dispatcher clock. The report compares peers only at their first dispatch. Resumptions, timestamp ties and older traces lacking observed acceptance need separate treatment. The gated service replay also confirmed FIFO when two ordinary requests shared a priority. [Overlapping turns and acceptance deltas](decision-peers.json) · [Gated request scenarios](devices.json.gz)

| Replay | Turns dispatched during a decision wait | First dispatch, earlier arrival | Equal timestamp | Later arrival |
| --- | ---: | ---: | ---: | ---: |
| screen-before | 3 | 3 | 0 | 0 |
| screen-after | 4 | 4 | 0 | 0 |
| screen-previous-release | 3 | 3 | 0 | 0 |
| serial-before | 1 | 1 | 0 | 0 |
| serial-after | 2 | 2 | 0 | 0 |

## Same-device workloads

Each service start replayed six coincident arrivals per role with identical package revisions, bindings, worker affinity, request parameters and fixed grants. Two starts per binary give twelve observations per role. The nearest-rank P95 is the largest of these twelve. A single resource lock covered the complete second crossover, with other test workloads and compilations kept outside it. Both arms met the 120 ms speech target on every arrival. [Second crossover](mixed-serial.json.gz) · [Both summaries](mixed-summary.json)

| Exclusive crossover | Control | Candidate |
| --- | ---: | ---: |
| ASR P95, ms | 35.07 | 40.24 |
| Decision P95, ms | 9.98 | 11.24 |
| Embedding P95, ms | 14.05 | 10.46 |
| Generation P95, ms | 370.49 | 372.37 |
| Generation, tokens per active second | 364.02 | 362.90 |

The candidate's slowest decision spent 9.30 ms waiting for dispatch. Of that wait, 6.16 ms overlapped work already running and 3.09 ms overlapped work dispatched after acceptance. [Tail requests for all four roles](tails.json)

The first crossover included compilation and Rust tests during the candidate window. Its second candidate start reached 30.51 ms decision P95. The record includes both crossovers. The exclusive experiment establishes output and grant parity and shows mixed changes in end-to-end timing. The last exclusive candidate start reached 0/5 earlier records across 330 comparable starts. [First crossover](mixed-screen.json.gz) · [Historical metrics](mixed-history.json)

## Package and device checks

All 388 frozen language requests matched across the six 0.8B, 4B and 8B panels. 0/12 measured rates reached their earlier high. The largest relative deficit was 0.371%. Each trace has a matching controller, activation and content receipt. The timing comparison splits each request at the package's decode-start timestamp and measures through client receipt. For single-token results, the whole elapsed time falls outside the decode window. Each delta uses the actual record holder for that metric. [Language rates and historical sources](language.json) · [Mean time differences by window](language-windows.json)

A CPU replica with a single occupied slot directed the urgent request to the GPU, where the background worker split eight steps into one and seven. With a spare CPU slot the background worker completed all eight in one turn. Both binaries made the same choices. The NPU graph and CPU ONNX replica passed their output checks. Overlapping CUDA diffusion calls reproduced the controls and fixed grant. The Omni Thinker produced the reference text for image, audio and combined input, including two interleaved sessions. Its text-only Python environment failed startup at image processor selection. The successful replay used the existing Omni environment. The opaque INT8 4B release reproduced six chat responses and the archived next-token distribution. A replacement CUDA worker retained its own fixed grant, returned 14 on a reused request ID and released all grants on stop. [Model outputs, routing and instance receipts](devices.json.gz)

The Rust workspace passed 198 tests. The standalone SDK passed 11 of those tests with service features disabled. The timing-report suites passed 6 tests. [Binary identities and test counts](builds.json)
