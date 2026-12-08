# Admission polling for opens and bound turns

An active session has an owner. When only continuations are waiting, their order can be computed without counting ready widths for new opens. Admission reuses one candidate vector during a pass and fills it independently for every request. Replicas compete by the existing policy. Model code, stage bindings and worker commands are outside this change. [Implementation](../../../../../src/platform/crates/dispatch/src/queue/routing.rs) · [Admission regressions](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Host cost with the device occupied

One dispatched holder keeps the queue busy. The other sessions have pending input. Each sample averages repeated unsuccessful admission polls, followed by a check that all work finishes after the holder releases the queue. Four starts per executable ran on CPU 3. Values below are medians of the four per-start means. The release bench can be repeated with `cargo bench --locked -p dispatch --bench continuation_ranking`. [Benchmark](../../../../../replays/benchmarks/scheduler_ticks/continuation_ranking.rs) · [Per-start data](polls.json)

| Bound sessions | Fresh opens | Before (ns/poll) | After (ns/poll) |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 143 | 109 |
| 8 | 0 | 590 | 426 |
| 64 | 0 | 4488 | 3273 |
| 256 | 0 | 18737 | 13775 |
| 0 | 64 | 4385 | 3300 |
| 32 | 32 | 5607 | 4323 |

## Four-model GPU service

Four service starts per binary used the same releases, input trace, bindings, CPU affinity, fixed grants and interactive scheduler. The starts ran in ABBA then BAAB order. Each role received 24 scheduled arrivals per arm. The measured latency starts at the scheduled arrival and ends when the client receives the reply. The replay also checks cancellation, streaming output and isolated reference outputs. [Raw service traces](mixed.json.gz) · [Per-start and pooled values](mixed-comparison.json)

| Metric | Before | After |
| --- | ---: | ---: |
| asr P95 (ms) | 34.92 | 32.52 |
| decision P95 (ms) | 11.84 | 10.94 |
| embedding P95 (ms) | 12.52 | 12.77 |
| generation P95 (ms) | 371.21 | 369.24 |
| Generation tokens per active second | 361.83 | 362.42 |

The candidate missed 0 audio deadlines. Its final start reached 0/5 independently recorded bests across 386 matching historical starts. The host benchmark isolates scheduler work. The shared GPU replay includes time spent waiting for other models to yield. [Historical comparison](mixed-history.json)

## Other execution paths

The short and long 0.8B, 4B and 8B panels reproduced all 388 frozen token sequences. Across the six decode and six end-to-end rates, 0/12 reached the corresponding historical best. [Panel rates](language.json) · [Traces and activation receipts](language)

On CUDA, the staged and whole-package runs produced the same final latent and ASR token sequence under equal grants. All four completed 144 denoising steps, including turns during the audio stream. A separate Intel NPU replay exercised the NPU graph while the CPU replica served a foreground request. A CUDA worker restart reused a request ID, and only the replacement worker returned the accepted result. Its fixed grant was released on stop. [Device receipts](devices.json.gz) · [Restart receipt](isolation.json)

The opaque pruned INT8 4B package reproduced the six chat outputs and the top-128 next-token result from the preceding build. The five warm chat requests had a median of 317.17 ms, compared with 316.99 ms in that build. Each timing set is from one start. [Service results](pruned.json.gz) · [Archived workload](../../../../evidence/4b/external-model-packages.json)

The Rust workspace passed 205 tests. The scheduler-free SDK library passed 11 tests. The Python service, SDK and activation suites passed 14 stage-entrypoint, result-encoding and reload tests. [Build identities](verification.json)
