# Worker activation and scheduling of waiting peers

MuxRT binds selected stage and transport plugins when a worker starts. The machine dispatcher uses the elapsed times of completed turns to estimate the cost of a future turn. The two operations have different owners. This comparison tests startup ownership and measures scheduling separately from model execution. [Execution layers](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#execution-layers)

## Plugin ownership

A runner preparation hook and a checkpoint plugin each received a private copy of the resolved plan. The regression edits the selected audio provider and the context limit inside both hooks. The activation still confirmed the original provider and the original boundary input. A nested Python ABI worker loaded its installed result encoder. Adding a same-named package alongside its worker script made the next activation fail before either the shadowing initializer or the model factory ran. Both installed stage providers and installed encoders use the same export resolver. [Activation regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py) · [Encoder service replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/result_encoder.py)

The final Python check ran 27 tests covering activation replacement, installed and release-local modules, result encoding, runner adapters, device memory providers and module identity. The opaque fallback also passed through the service and the offline SDK. A timed-out worker's late replies were exercised on three input paths. The release passed 192 Rust workspace tests and 21 minimal-feature tests. The standalone SDK's normal dependency tree excludes the dispatcher. [Build identities](builds.json)

## Cost of stage history

The estimator starts at the most recent sample. It stops at an exact match, otherwise it uses the nearest observed smaller width for the same stage. At 256 observations, the time per call in nanoseconds was as follows. Each value is the average of two process means, with 1,000 warmups and 100,000 timed calls per case. Both versions used the same optimized microbenchmark on CPU 14, in A–B–B–A order. [Benchmark](../../../../benchmarks/scheduler_ticks/timing_history.rs) · [All history sizes](timing-history.json)

| Operation | Previous | Updated |
| --- | ---: | ---: |
| Latest exact estimate | 1,043.7 | 7.7 |
| Oldest exact estimate | 1,004.5 | 831.0 |
| Extrapolate latest stage | 1,059.8 | 128.5 |
| No matching stage | 1,021.4 | 1,016.6 |
| Update latest sample | 1,212.8 | 29.7 |

The 16-plan public service test activated a release-local stage and executed 32 no-op steps per request. Across two starts and 202 timed requests per arm, median first-step latency was 24.22 and 24.85 µs. Median request latency was 0.484 and 0.497 ms. The isolated lookup saving did not translate to an end-to-end gain in this workload. [CPU measurements](ticks.json.gz)

## Queue order on a shared GPU

The experimental controller uses observed opening cost as a tiebreaker for warm same-priority peers at the same queue age. The control retains its normal ordering. A gated worker held the GPU while the public service acknowledged an embedding request followed by a decision request. Each arm ran 20 pairs per start over two independent starts. Both outputs matched their isolated results. Each worker kept its stage bindings and fixed grant.

| From gate release to completion | Default median | Experimental median | Default P95 | Experimental P95 |
| --- | ---: | ---: | ---: | ---: |
| Decision | 3.129 ms | 0.777 ms | 3.792 ms | 1.099 ms |
| Embedding | 2.457 ms | 3.365 ms | 2.918 ms | 4.757 ms |

Embedding ran first in all 40 control pairs. Decision ran first in all 40 experimental pairs. A separate service test verified that a higher priority or deadline still took precedence. The experiment remains outside the shipping policy because accelerating decision consistently delayed embedding in this workload. [GPU pairs and receipts](queued-gpu.json.gz) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/queued_peers.py) · [Priority and deadline controls](socket-order.json) · [Experimental diff against the timing build](shorter-opens.patch)

## Four models on one device

The first six starts used control, timing, experimental, experimental, timing, control order. All used the frozen generation, Whisper, BGE and decision releases with a 42 ms slice and 120 ms audio response target. Each of the three pooled columns contains 12 requests per role. The final column is one additional start after the activation changes, with six requests per role. Each start reproduced its controls, retained the same bindings and fixed grants, exercised cancellation and met every audio target.

| Metric | Control | Timing | Experimental | Final worker |
| --- | ---: | ---: | ---: | ---: |
| Speech P95, ms | 35.15 | 39.51 | 36.38 | 30.99 |
| Generation P95, ms | 370.33 | 374.68 | 371.56 | 366.86 |
| Embedding P95, ms | 12.72 | 13.96 | 11.91 | 11.96 |
| Decision P95, ms | 13.02 | 9.52 | 7.46 | 10.24 |
| Active generation, tok/s | 362.82 | 361.86 | 363.67 | 361.65 |

The final start missed all five individual records across 271 prior matching starts. These tail estimates use small samples. The acknowledged GPU pairs above provide the controlled ordering comparison. [Per-start and pooled results](mixed-summary.json) · [Complete traces](mixed.json.gz) · [Historical comparison](mixed-history.json)

## Other device and task boundaries

The native Intel NPU graph retained its 2 MiB base grant, returned and regained 1 MiB, and stayed available after a failed wider allocation. The Qwen2.5-Omni Thinker matched reference image, audio and combined outputs, including interleaved sessions. These runs used the updated dispatcher before the final Python activation changes. [NPU receipts](npu.json) · [Omni outputs and bindings](omni.json)

The final worker also ran 48 three-step CUDA denoising requests alongside streaming Whisper on each of four starts. The two opaque and two stage-bound starts reproduced the same final latent and 23 speech tokens. Between 36 and 65 denoising turns were dispatched during the audio stream. [Diffusion and audio results](diffusion.json.gz)

A replay fixture overrode the optimized Whisper release's declared 384 MiB outside-pool allowance with 192 MiB. With the stage active, the worker reported 982 MiB of driver usage against a 936 MiB peak and the host rejected the activation. The fixture now uses the normal deployment resolver, including its default for older releases. With the declared allowance, all four opaque and stage-bound crossovers completed. Whisper retained 936 MiB and the denoiser retained 420 MiB on the GPU. Each replay reproduced the latent and the transcript. [Complete optimized crossovers](diffusion-optimized.json.gz) · [Stage-bound control](bound-speech-diffusion.json)

## Frozen language outputs and rates

The final worker reproduced all 388 token sequences on the Qwen 0.8B, 4B and 8B short and long panels. The release revision, compute device, fixed reservation, stage bindings and CPU affinity matched the frozen receipt for each panel. All twelve decode and whole-request rates were 0.020% to 0.186% below their individual matched historical highs. The intermediate timing-only worker also matched 388 sequences and missed all twelve highs. This gate compares independent historical maxima and does not establish a statistically significant performance difference. [Final rates](language.json) · [Final traces and receipts](language) · [Timing-only rates](timing-language.json) · [Timing-only traces](timing-language)
