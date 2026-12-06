# Device binding, worker activation and grant checks

Device providers declare input restrictions, batch residency and worker launch options during target resolution. A six-case comparison produced identical serialized plans and worker commands for managed Python, package-owned Python ABI, native ABI, a device-provided worker, a provider extending a managed worker and a native worker using provider options. The packaged worker resolves stage exports, task adapters and speculative decoding adapters through the same source check. Both installed adapter roles were exercised in a fresh worker with and without a same-named module on the release import path. The conflicting loads stopped before model construction. The task runner, stage entrypoint and speculative package suites passed 18 tests. The Rust workspace passed 189 tests and the minimal build passed 21.

## Dispatcher cost

The measured controllers were built from 5dbd17e and 90b9cb2. Warm dispatch still checks the logical ledger. A turn with zero added demand and no existing deficit can proceed without computing the physical headroom projection. Optional growth and competing warm routes request it when needed. All candidates in one admission pass share the same view.

With 16 fixed-grant instances on a sampled domain, the median across four starts per build was 2041 ns before and 1720 ns after for a warm request, including enqueue, dispatch and completion. The release-mode Rust fixture ran 100,000 timed requests per start on CPU 12, in two A–B–B–A blocks. In a separate four-plan service benchmark, the 28-step package used a local stage provider. Client, service and worker used CPUs 15, 12 and 14 respectively. The median of 804 measured requests per build was 0.4200 ms before and 0.4126 ms after. The service workload includes IPC. [Dispatcher trials](fixed-grants.json) · [Service trials](pinned-service.json.gz)

## Four models on one CUDA device

Two starts per binary in A–B–B–A order produced 12 arrivals per role and build. Both binaries used the same Python worker code, release identities, bindings, CPU placement and grants. Generation tokens, streaming speech, decision output and embedding vectors matched the frozen controls. Both builds met every 120 ms audio deadline. P95 is the largest observation at this sample size.

| Controller | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 35.95 | 370.33 | 12.43 | 11.05 | 360.02 |
| Current | 31.51 | 367.27 | 13.20 | 13.48 | 363.50 |

The first candidate start reached 0 of five historical individual bests across 250 matching starts. [Raw runs](mixed.json.gz) · [Timing](mixed-summary.json) · [Historical comparison](mixed-history.json)

## Cross-family qualification

The staged Qwen2.5-Omni Thinker matched its resident reference and the archived image, audio and combined output sequences. Two overlapping requests also matched their isolated results. The Intel NPU diffusion package reproduced its three resident graphs, stage bindings, fixed backing and SDK/service results. The CUDA elastic donor replay used a real packed weight loader and a controlled device sampler. It exercised a resource release followed by readings above and below the admission threshold. [Omni replay](omni.json) · [NPU replay](npu.json) · [CUDA grant recovery](elastic.json)

All 388 responses on six Qwen panels matched their frozen token sequences. The candidate attained 1 of 12 historical rate maxima across short and long requests for 0.8B, 4B and 8B packages. Recorded rates include decode and whole-request throughput. Each panel checked the release, bindings, worker affinity and fixed grants at startup. [Rate comparisons](language-report.json) · [Traces and receipts](language)
