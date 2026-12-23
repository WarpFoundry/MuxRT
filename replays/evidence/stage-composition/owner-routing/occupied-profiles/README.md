# Route availability and model-owned prefill boundaries

## Machine admission

The ordinary scheduler drops local routes whose compute queues are occupied before it ranks execution cost. A pending or necessary release installation can still progress. Requests involved in deadline forecasts and requests requiring per-route diagnostics retain the full ordering. Each new admission reads current occupancy. Tests cover simultaneous readiness on independent queues, the first eligible plan when costs tie, traced busy replicas, and preparing a remote profile while a local replica of the same model waits for the GPU. [Scheduler](../../../../../src/platform/crates/dispatch/src/queue/admission.rs) · [Admission regressions](../../../../../src/platform/crates/dispatch/tests/admission.rs)

The CPU-only crossover used CPU 18 and control/release/release/control order. Each process timed 10,000 polls or dispatches after 200 warmups. The occupied test used one waiting request. A separate policy counted cost evaluations. At 64 occupied profiles the count fell from 64 to zero. The runnable test measured dispatch alone, checked the selected plan and completed each request outside its timed interval. Values are medians of the two per-process means. Run `cargo bench --locked -p dispatch --bench route_profiles` for occupied queues and append `-- --runnable` for available queues. [Measurements](scheduler.json) · [Benchmark](../../../../benchmarks/scheduler_ticks/route_profiles.rs)

| Eligible profiles | Occupied queues | Prior µs | Release µs |
| ---: | --- | ---: | ---: |
| 8 | all | 0.83 | 0.71 |
| 8 | half the profiles | 1.44 | 1.41 |
| 8 | none | 1.28 | 1.30 |
| 16 | all | 1.60 | 1.36 |
| 16 | half the profiles | 2.36 | 2.21 |
| 16 | none | 2.22 | 2.23 |
| 64 | all | 6.39 | 5.39 |
| 64 | half the profiles | 7.31 | 6.94 |
| 64 | none | 7.38 | 7.31 |

## Cause of the preceding latency increase

In the preceding release, the embedding and decision P95 requests took 13.71 and 13.40 ms from scheduled arrival to client completion. They waited 7.29 and 8.57 ms for their first dispatch. Of that time, 5.96 and 6.02 ms overlapped a generation prefill already in flight. These measurements attribute the increase to the specific arrivals in that pair of starts. [Request-specific attribution](tail-arrivals.json) · [Original runs](../../plugin-boundaries/session-anchors/mixed.json.gz)

## Optional prefill provider

The experimental CUDA provider for the Qwen hybrid prefill stage checks for a waiting peer just after it constructs a fresh cache. On a signal it synchronizes the input stream and hands off. That session consumes the same cache on resumption. Subsequent layer handoffs and the uncontented first pass keep their existing execution path. The worker uses the existing shared hint and progress protocol. Six interleaved GPU cases matched all 50 reference tensors per case and all output tokens. The cases covered early stop, one-token input, simultaneous same-shape requests and adjacent prompt lengths. A weak reference confirmed cache release after dropping the suspended test state. [Patch for the frozen release](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/occupied-profiles/cache-provider.patch) · [Fidelity results](cache-fidelity.json)

An independent process published the hint at four delays after the worker opened a request. After 750 ms of idle time the new provider observed four of 24 signals at the cache boundary. Later signals were observed at a layer boundary. The extra sampling and synchronization in this diagnostic are separate from the socket latency timings. Reproduce with the Qwen3.5-0.8B interactive position-table package, the [frozen input](../../plugin-boundaries/prefill-signal/reference.jsonl.gz), and `prefill_signal_latency --idle-ms 750 --delays-us 0 300 1000 3000 --repeats 6`. Run [composed_prefill_states](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/composed_prefill_states.py) with `--cache-handoff --neighbor-lengths` for cache ownership and tensor parity. [Signal timing](signal.json.gz)

Each arm of the final service crossover ran two fresh starts, six coincident arrivals per role per start, in established/candidate/candidate/established order. The four deployed models, inputs, other stage bindings, grants, CPU placement, controller, request limits and outputs were checked. The only changed release in the paired rows was the generation prefill provider. The candidate handed off at the cache boundary 2 times in 12 requests. Generation during active requests measured 363.52 and 362.63 tok/s. With 12 requests per role nearest-rank P95 is the slowest request. Both arms met all 120 ms audio deadlines. On the earlier controller, pooled ASR P95 moved from 33.34 to 38.28 ms and generation P95 from 369.21 to 373.86 ms. Both crossovers improved embedding and decision P95, while the other roles varied between starts. The candidate remains an experiment. [Paired starts](mixed.json.gz) · [Summaries](mixed-summary.json)

| Role | Established prefill P95, ms | Cache boundary P95, ms |
| --- | ---: | ---: |
| asr | 35.07 | 31.70 |
| generation | 371.90 | 367.49 |
| embedding | 12.07 | 10.09 |
| decision | 12.37 | 9.92 |

Each uncontented prefill arm also served the same 48-prompt/repeat short panel twice. All 96 sequences per arm matched and the fixed grants remained equal. Pooled decode throughput was 372.198 and 372.468 tok/s. Whole-request throughput was 336.211 and 335.972 tok/s. [Independent starts](single.json) · [Per-request traces and bound plans](single)

## Independent workloads and ownership

On the physical Intel NPU the offline SDK and shared service each returned the reference three-step latent. Driver busy time advanced by 4,354 and 4,142 µs respectively. The 3B Omni package matched the archived image, audio and combined output sequences, including an interleaved image/audio pair. Four same-GPU diffusion/speech runs each checked 48 images, 576 denoising steps, six audio chunks, the final transcript and the two fixed grants. The longest scheduled-to-reply audio time was 35.44 ms. A separate fixed-instance test timed out an old worker while reusing the request ID on its replacement. The old receipt could neither complete the new request nor release its 416 MiB CUDA reservation. The grant was released after the replacement stopped. [NPU receipts](npu.json) · [Omni outputs](omni.json) · [Diffusion and speech](diffusion-audio.json.gz) · [Replacement and grant](fixed-owner.json)

The Rust workspace passed 210 tests and the SDK-only build passed 22. Python activation and stage entrypoint suites passed 12, profiling and benchmark policy suites passed 14, and the local placement and delayed streaming reply fixtures completed successfully.

## Frozen generation release gate

The three-model, six-panel service run retained the established MTP, XPress and DSpark releases from the previous qualification. Each panel validated its activation receipt, policy and every generated token. The release matched all 388 sequences and reached 1 of 12 historical throughput maxima. The first scheduler revision matched 388 sequences and reached 2 of the previously archived maxima. These were separate controllers. The final maxima include the first pass. Each metric uses its own best matching source and the original frozen reference. [Release rates and sources](language.json) · [Release traces](language) · [First pass](first-language.json) · [First-pass traces](first-pass)

| Panel | Requests | Decode tok/s | Δ vs best | Request tok/s | Δ vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 366.794 | -0.360 | 351.445 | -0.560 |
| 08b-short | 48 | 373.016 | -0.344 | 336.535 | -0.646 |
| 4b-long | 64 | 124.655 | -0.075 | 119.542 | -0.105 |
| 4b-short | 42 | 249.931 | -0.247 | 219.097 | -0.404 |
| 8b-long | 64 | 112.546 | -0.003 | 105.659 | +0.007 |
| 8b-short | 42 | 218.214 | -0.375 | 188.670 | -0.403 |
