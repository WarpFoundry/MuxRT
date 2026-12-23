# Executable plans and instance receipts

A fixed reservation folds private workspace, sessions and device state into the amount charged to the model. The service previously described that accounting plan to clients, so input workspace tiers disappeared from the public catalog. It now describes the worker plan while filtering it against current device health. The worker activation owns the confirmation of selected stages and the result encoder. Package diagnostics cannot publish an unselected binding under either reserved field. The default opaque package continues to return its own diagnostic fields.

The Rust service regression queries both fixed and elastic plans through a queue going offline and recovering. The socket regression starts three model profiles on one queue, exercises two encoders, checks their separate receipts and verifies that an invalid encoder fails independently. [Service regression](../../../../../src/platform/crates/host/src/service/tests.rs) · [Encoder regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/result_encoder.py)

## Device-specific stage files and calibrated shapes

A device profile can share provider declarations with another profile and ship only the local modules its selected slots require. Catalog construction still validates provider IDs and entrypoint syntax. Selecting a local module excluded from the target's files rejects the plan during resolution. The service and SDK regression runs with that file omitted and separately verifies rejection when the same file becomes mandatory. The planner change produced identical plugin plan data for the twelve existing benchmark targets. [Target selection](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/planning/plugins.py) · [Service and SDK regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py) · [Target comparisons](planner-parity.json)

A real CUDA package exposed a local projection stage and omitted its alternate module from the device target. Before its first activation, the service reported the declared 4 and 8 MiB workspace tiers. Profiling a 24-row input measured a transient 96 MiB allocation. Both tiers then reported the measured 96 MiB floor, while the scheduler held a single 640 MiB grant. After restart the service published the calibrated tiers from cache before the first request. Both workers confirmed the same stage and computed the expected values. [Two starts and budgets](profiled-directory.json) · [GPU replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/profiled_model_directory.py)

## Worker report delivery

The dispatcher consumes accounting fields before moving the worker's telemetry object into the trace sent to the client. Eight service starts compared the previous and updated ownership on CPUs 12–15. Each start submitted 121 warm requests at each size. A stateless CPU worker returned pre-encoded finite binary64 values as resource telemetry. The client verified every value. The measurements include worker transport, scheduling and socket delivery.

| Binary64 values per report | Previous median, µs | Updated median, µs |
| ---: | ---: | ---: |
| 16 | 46.51 | 45.36 |
| 1,536 | 348.93 | 338.22 |
| 8,192 | 1,794.85 | 1,681.37 |

Reproduce with the [socket benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/stateless_outputs.py) using `--kind float --trace-resources --requests 121 --sizes 16 1536 8192`. The result measures numeric report handling. [All samples](trace-delivery.json.gz) · [Pooled medians](trace-summary.json)

## Four models sharing the GPU

The baseline and shipping controller each ran four independent service starts on the RTX 5060 Ti. Each role submitted six coincident requests per start using the same releases, fixed grants, worker affinities, 42 ms turn slice and 120 ms speech target. The table reports nearest-rank P95 over 24 requests per role in each column. All starts verified reference tokens, transcripts, embedding vectors and decisions, cancellation and fixed-grant retention. The shipping controller exposed BGE's selected result encoder and the worker confirmed it in every start.

| Metric | Baseline | Shipping |
| --- | ---: | ---: |
| Speech P95, ms | 36.24 | 35.49 |
| Generation P95, ms | 371.20 | 369.41 |
| Embedding P95, ms | 12.89 | 12.90 |
| Decision P95, ms | 13.21 | 10.79 |
| Generation throughput during active requests, tok/s | 361.57 | 362.56 |
| Speech deadlines missed | 0 | 0 |

On the shipping decision P95 request, 7.03 ms elapsed before the first dispatch and 1.10 ms from dispatch to service completion. Recorded speech and embedding turns overlapped 2.90 and 4.02 ms of that queue interval. The shipping generation P95 request spent 31.80 ms waiting for its first dispatch and 335.04 ms from dispatch to service completion. Each shipping start missed all five individual performance records across 290 comparable historical starts. The small paired differences above are observations from this replay. [Per-start values and P95 attribution](mixed-summary.json) · [Historical records](mixed-history.json) · [Raw requests](mixed.json.gz)

## Other model families and instance isolation

- The pruned INT8 Qwen3.5-4B package ran its packaged code, weights and operators. Six chat outputs and the next-token top-128 IDs, log probabilities and tail matched the recorded reference. The median of five warm chat requests was 318.22 ms, compared with 323.34 ms in the frozen replay. [Service results](pruned.json)
- Whisper and a three-step CUDA DDIM denoiser ran together in four starts. Each start completed 48 denoising jobs. Between 35 and 51 denoising turns ran during the audio stream. Both the opaque and stage-selected configurations reproduced the latents and transcription. [Replays](diffusion.json.gz)
- The BF16 Omni Thinker reproduced the frozen image, audio and combined text outputs. Overlapping image and audio sessions matched their isolated results. This covers the Thinker's text output path. [Stages and outputs](omni.json)
- The physical Intel NPU executed the original graph after a wider graph failed. It retained the 2 MiB base allocation, confirmed the 1 MiB trim and reused the wider graph after its grant was restored. [NPU receipt](npu.json)
- A CUDA worker timed out while a fixed-grant request was in flight. Its retired pipe closed. The replacement process completed the reused request ID, held its own 416 MiB grant and released it on stop. [Instance receipts](fixed-replacement.json)

The default Rust workspace passed 194 tests and the SDK-only configuration passed 22. The SDK-only normal dependency tree contains `muxrt`, `contracts` and `host-state` from the workspace. The dispatcher depends on `contracts` and `host-state`. [Build identities](builds.json)

## Whole optimized releases

The six Qwen panels used the frozen prompts, generation policy, device placement, worker affinity, selected stages and fixed grants for each release. Both controller builds reproduced all 388 expected token sequences. The intermediate directory build reached two of twelve historical throughput highs, both on the 8B long panel. The shipping controller reached zero of twelve when compared with the archive including that intermediate build. Its largest shortfall was 0.195%. Rates below are aggregate tokens per second. The request rate includes the first token and end-to-end request time.

| Panel | Matched sequences | Decode tok/s | End-to-end tok/s |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 366.78 | 351.43 |
| 08b-short | 48 | 372.84 | 336.49 |
| 4b-long | 64 | 124.70 | 119.61 |
| 4b-short | 42 | 249.96 | 219.09 |
| 8b-long | 64 | 112.43 | 105.55 |
| 8b-short | 42 | 218.25 | 188.80 |

[Shipping comparisons](language.json) · [Shipping receipts and outputs](language/) · [Intermediate comparisons](directory-language.json) · [Intermediate receipts and outputs](directory-language/)
