# Activation receipts and terminal-worker profiling

A package can advertise a single terminal forward during HELLO or after binding its runner during LOAD. Calibration and fixed-memory readiness now use that selection for every single-row dummy input. Cooperative sessions retain their step protocol. A terminal profiling case requires a complete output and one execution step. An existing persistent profile is remeasured after upgrading to this profile format.

The calibration regression uses a standalone ABI worker on CUDA that accepts INFER, exposes the real process memory sampler and backs its fixed allocation. It implements neither OPEN nor TICK. The old controller attempted OPEN on the first calibration row, and the service reported restart backoff. With the fixed controller each negotiation mode used two independent workers. The profiling worker measured a 252 MiB peak. The instance worker ran the same dummy forward, confirmed its 640 MiB grant with 320 MiB of private pool backing, and processed the real input [4, -2], returning [8, -4]. A dummy case allowed three steps and executed once. The direct SDK regression also rejects a terminal probe returning null. [Previous commands](previous-profile.json) · [CUDA command streams, measurements and receipts](profiles.json) · [Controller digests](controllers.json) · [Replay](../../../../runtime/terminal_profile.py)

The SDK startup regression exercises a package that supplies its own probe and fixed-memory fields despite having neither a declared probe nor a fixed grant. Before the fix those two claims appeared in the public load report. The host now publishes the fields only after the corresponding startup checks. The model's own package-version diagnostic survives. The Intel NPU independently exercised elastic graph widening, release, regrant and a failed wider activation. The resident graph retained its 2 MiB baseline and all successful outputs matched. [SDK receipt regression](../../../../../src/products/muxrt/tests/sdk_package_warmup.rs) · [Intel NPU run](npu.json)

## Queue delay and captured output storage

In the preceding four-model replay the worst candidate decision spent 8.30 ms waiting and 0.82 ms after first dispatch. Generation prefill occupied 5.93 ms of its wait and embedding occupied 2.29 ms. The mixed replay now retains the decision worker's own turns, and the session setup timings where workers supply them. [Earlier tail attribution](previous-decision-tail.json)

The experiment below used the same pre-change controller in all four starts. The optional package wrote the final addition of a captured Qwen prefill subgraph directly into its preallocated output. It still copied that output into request-owned storage before another replay. Only the provider implementation changed. The checkpoint, other implementations, four stage-bound model plans apart from the generator revision, fixed grants, worker affinity and arrivals were held constant. Six interleaved CUDA state cases matched eager execution at 50 tensors each and reproduced their individual outputs. The test also checked release of a suspended request. [Experimental provider patch](graph-output.patch) · [Interleaved state checks](graph-states.json)

Two starts per arm in A–B–B–A order produced twelve scheduled arrivals per role per arm. The P95 is the maximum at this sample size. Both arms held their fixed grants, confirmed cancellation, reproduced isolated outputs and met every 120 ms audio target. Timings include ordinary host and device variation.

| Package | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 33.42 | 368.77 | 14.12 | 13.35 | 362.845 |
| Experimental | 38.60 | 372.11 | 12.55 | 12.85 | 362.846 |

In this crossover both worst decision waits overlapped speech encoding and embedding. The package change did not improve generation throughput materially and the speech tail increased. The existing provider remains selected. [Arrival traces](graph-service.json.gz) · [Tail intervals](graph-service-summary.json) · [First GPU boundary after idle and on immediate reuse](graph-first-turn.json.gz)

## Production path checks

The updated controller ran the original four-model releases. All six streaming speech deadlines were met. The outputs, embeddings, fixed reservations, stage bindings and cancellation behavior agreed with the frozen workload. This single start met 0 of 5 individual historical bests in 258 comparable starts. The Omni Thinker replay checks image, audio and combined inputs against the package's resident reference as well as overlapping sessions against isolated outputs. [Final four-model run](final-mixed.json.gz) · [Service metrics](final-mixed-summary.json) · [Historical comparison](mixed-history.json) · [Omni activation and outputs](omni.json)

Six short and long Qwen panels (0.8B, 4B and 8B) reproduced all 388 frozen outputs token for token. Only the short 8B panel reached both historical highs. Its decode and end-to-end rates were 0.013% and 0.075% above their previous records. The other ten rates fell between 0.018% and 0.167% below their previous highs. The workspace and minimal-feature Rust suites passed 189 and 21 tests respectively. [Per-panel throughput and comparison traces](language-report.json) · [Raw traces and activation receipts](language)
