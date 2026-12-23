# Routing an urgent request across active replicas

A device plugin publishes compute queues and their physical memory domains. Local deployment applies explicit placement before asking a provider to bind a model. A CUDA profile or execution-tier override follows the physical pool across queue aliases. The process-wide inventory remains available to memory admission. A catalog regression records every binding-hook invocation and checks two independently named queues with different backing. [Catalog](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/products/muxrt/tools/catalog.py) · [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/device_plugins.py)

The model worker negotiates the kind of forward it can execute. The instance reports that result at load. The service tracks whether its current command can return unfinished work. The dispatcher uses that information to select a replica for an urgent request. An independent admissible queue takes precedence. When both candidates are busy, an already loaded cooperative worker takes precedence over one still loading. The model owns the safe point and intermediate state. [Host-side turn state](../../../../../src/platform/crates/host/src/service/yield_hint.rs) · [Replica selection](../../../../../src/platform/crates/dispatch/src/queue/turn_routes.rs)

## Controlled foreground handoff

Each arm ran four independent repetitions per condition. The background worker deliberately takes 4 ms per unit. The timer starts when the test releases its first gated unit and ends at the foreground reply. These measurements isolate scheduling delay. Both arms completed all eight units. The previous controller completed them in one turn. The current controller yielded after one and finished the other seven after the urgent request. [Public service fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/terminal_handoff.py) · [All observations](handoff.json)

| Preferred replica at foreground arrival | Previous median, ms | Current median, ms |
| --- | ---: | ---: |
| Running an indivisible forward | 33.27 | 4.54 |
| Loading, released before the background gate | 33.41 | 5.21 |
| Loading, held until the foreground reply | 33.61 | 4.74 |

The Intel NPU ran the compiled graph, and an independent CPU replica evaluated the matching ONNX model. The harness suspended its own NPU worker temporarily so the CPU had to serve the urgent prediction. Both versions produced the same CPU and NPU errors against the reference. The CPU background changed from one eight-unit turn to turns of one and seven. On CUDA, two grants of 1,024 MiB stayed reserved. A 1,023 MiB physical sample suppressed the hint. With sufficient headroom the foreground ran between background turns. [NPU fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/npu_terminal_handoff.py) · [CUDA fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/fixed_handoff.py) · [Device receipts](devices.json)

## Four models sharing one GPU

Four starts ran in previous–current–current–previous order with identical arrivals, package bindings and fixed grants. Each arm includes 12 requests per role. At this sample size the nearest-rank P95 is the largest observation. All speech requests met the 120 ms deadline. Both arms preserved the reference outputs, reservations and cancellation behavior. [Raw replays](mixed.json.gz) · [Per-start and pooled results](mixed-summary.json)

| Metric | Previous | Current |
| --- | ---: | ---: |
| Speech P95, ms | 37.36 | 35.23 |
| Generation P95, ms | 372.35 | 370.92 |
| Embedding P95, ms | 13.30 | 11.10 |
| Decision P95, ms | 10.35 | 11.27 |
| Generation tokens per active second | 361.39 | 362.95 |

The slowest current decision waited 8.75 ms for its first dispatch. Recorded generation and embedding turns overlapped 5.99 and 2.70 ms of that interval. This workload gives all four models a single compute queue. It measures a different contention case from a request eligible for two replicas. The last current start met zero of five prior records across 322 matched historical starts. [Queue intervals](queue-delays.json) · [Historical comparison](mixed-history.json)

## Generation fidelity and device qualification

Six frozen short and long generation panels for 0.8B, 4B and 8B reproduced all 388 reference sequences. Each measured controller and trace has a SHA-256 receipt. Each panel kept its reference deployment and token policy. On this run all twelve decode and end-to-end token rates fell below their respective historical maxima, with a largest relative gap of 0.247%. [Panel results](language.json) · [Controller identities and test counts](builds.json)

The separate physical CUDA alias test ran a weighted projection through both service and SDK and returned the expected value of −2. Its physical memory profile was reused on two of five service starts. The elastic execution tier reported workspace on the physical GPU UUID. This fixture uses a resolved catalog. The placement regression above exercises the catalog CLI and its override files. The Rust workspace passed 196 tests, the standalone SDK passed 11, and the five Python activation and plugin suites passed 27. [CUDA alias receipts](profile-alias.json)

To repeat the controlled foreground test, run the same command against each release binary, adding the previous-mode flag for the control. The historical rate report can also be regenerated against a checkout containing only the preceding archive.

```sh
python3 -m tests.scheduler.terminal_handoff /path/to/previous/muxrt --previous
python3 -m tests.scheduler.terminal_handoff /path/to/current/muxrt
python3 -m tests.plugins.device_plugins
python3 -m tests.plugins.local_stage_placement
```
