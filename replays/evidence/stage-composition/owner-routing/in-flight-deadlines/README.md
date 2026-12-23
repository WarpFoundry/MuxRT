# Dispatch ordering with deadlines already in flight

A running request used to enter the admission ranking again. Its hard deadline
could suppress a waiting stream's response target on an independent queue.
Machine control now ranks only turns that can be dispatched. The executing
instance retains its grant, deadline tracking and cancellation boundary.
The dispatcher builds the occupied queue set only if ranking produces a
candidate. The prewarm path checks its pending list before inspecting resident
instances. [Scheduling change](../../../../../src/platform/crates/dispatch/src/queue/routing.rs) ·
[Regression tests](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Real Whisper streams on one GPU

Two resident Whisper instances bound the same speech stages to distinct workers
on an RTX 5060 Ti. Each reserved 936 MiB of GPU memory and 1,040 MiB of host
memory. CPU and GPU counters held one real turn on each device. The CPU request
had a hard deadline. The older background stream and the newer audio stream
both submitted the complete JFK recording while the GPU was occupied. The
audio append carried a 1 ms soft target to make the ranking decision observable.
After both appends were accepted, the GPU counter finished. The CPU request
continued until both transcriptions completed. The comparison uses the
dispatcher's timestamps from the counter completion to the audio stream's first
dispatch. The two pairs used opposite service start orders.

| Build | First stream dispatched | Pair 1 (ms) | Pair 2 (ms) |
| --- | --- | ---: | ---: |
| Previous | Background | 8.562 | 9.027 |
| Current | Timed audio | 0.054 | 0.053 |

Both streams reproduced the frozen transcript and identical token IDs in
every start. Their fixed grants survived the overlap. These times isolate the
choice of the next runnable stream. Each recording still required multiple GPU
turns. [Worker grants, events and outputs](speech-order.json.gz) ·
[Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/stream_dispatch_order.py)

## Host scheduling cost

With one active request, one pinned peer and one ordinary request, the
dispatcher took less time per poll in all twelve combinations of resident
count, replica count and deadline presence. With four resident plans and one
replica, the timed case fell from 792 to 500 ns. Each value is the mean of two
starts on CPU 12, each with 100 warmups and 10,000 measured polls. Run the
dispatch crate's `busy_admission` benchmark to reproduce these shapes.
[Samples and build hashes](host-summary.json)

A separate public-service fixture returned 28 timestamped steps per request
through a release-local stage plugin. With the process tree sharing CPUs 12–15,
four starts per build gave a pooled median of 0.406 ms before and 0.446 ms
after. The starts used both crossover orders, 20 warmups and 201 measured
requests each. A second eight-start crossover pinned controller threads to
CPU 12, the model worker to CPU 14 and the client to CPU 15. The medians were
0.420 and 0.419 ms. The shared-CPU overhead remains observable. The device
panels below measure performance with real forwards.
[Service and admission samples](host-trials.json.gz) ·
[Separate CPU samples](fixed-cpus.json.gz) ·
[Service fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/benchmark.py)

## Device regressions

The four resident CUDA models ran the same six coincident arrivals per role
and two starts per build in previous, current, current, previous order. All
outputs matched, including the embedding vectors. All four fixed grants
remained constant and every audio deadline was met. P95 is the slowest of
twelve arrivals per role. The controller's first current run reached zero of
five individual bests from 246 prior matching service starts.
[Traces](mixed.json.gz) · [Timing](mixed-summary.json) · [History](mixed-history.json)

| Build | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 40.42 | 373.25 | 14.89 | 11.31 | 361.95 |
| Current | 34.40 | 368.98 | 13.31 | 12.52 | 361.74 |

For mixed replay, use the position-table Qwen 0.8B, Whisper interactive
encoder 0–2 and numeric-JSON BGE releases. Pass `--package-default
--coincident-arrivals --worker-cpus 0 1 2 3 4 5 6 7 --response-target-ms 120
--step-slice-ms 42 --asr-outside-pool-mib` to the mixed harness. The last flag
uses the package's declared partition. An initial setup run used the harness's
older partition and failed fixed-memory admission before producing timing
samples. The matched runs used identical package partitions throughout.

The 0.8B, 4B and 8B language panels had matching release revisions, worker
bindings, grants and policies. They reproduced 388 of 388 reference sequences
and reached three of twelve historical throughput records, both short 0.8B
rates and the short 8B decode rate.
[Per-panel values and historical comparisons](language-report.json) · [Receipts](language)

The physical Intel NPU diffusion fixture reproduced its previous three-graph
result through the service and offline SDK. In a separate CUDA test a retired
worker's late reply did not release the replacement's 416 MiB grant or
complete its request. Stopping the replacement released the grant. The
workspace passed 189 Rust tests and the minimal build passed 21. The three
delayed-reply protocol modes also passed. [NPU](npu.json) · [Worker replacement](replacement.json)
