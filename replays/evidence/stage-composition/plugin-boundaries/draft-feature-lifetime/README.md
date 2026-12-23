# Plugin binding receipts and decoder memory lifetime

## Binding ownership

A package may attach diagnostics to its runner. The Python worker now publishes the stage map and result encoder from its own completed activation. An opaque package can still publish weight and backend diagnostics. A package with a selected encoder and no stage bindings now reports just that encoder. Previously, the Rust host cleaned the public report, while a direct ABI consumer could see a different selection. The regression covers opaque execution, a single bound stage, an encoder alone and an explicitly empty stage map. [Worker activation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/activation.py) · [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py)

The machine controller holds the fixed grant. The worker owns the model activation. Inside that worker, the DSpark plugin owns the proposal cache, prompt features and the handoff to its verifier. It releases the full prompt feature tensor as soon as tree proposal consumes it, releases temporary projection outputs before target verification, and skips assembling draft features when the remaining token can be obtained from the target prefix verifier. Linear and tree paths retain their confirmed target anchor. The service receives the same work counts and phases. [Decoder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/plugins/llm/decoding/dspark.py) · [Reference tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/dspark_reference.py)

## Device measurements

On 14 distinct Qwen3-8B prompts with a 16-token cap, each verification suspension produced identical tokens and confirmed work across the two packages. The comparison synchronized the device at each step, sampled the CUDA asynchronous pool and subtracted the individual request's initial allocation. The first verification was nonterminal in every case. Median live growth after that verification fell from 15.213 to 12.314 MiB. Median peak growth across each complete request was 38.286 MiB in both runs. Both workers held a 15,360 MiB CUDA grant. [Per-step readings](pool.json.gz) · [Pool probe and replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/dspark_prefill_memory.py)

The throughput runs used uninstrumented packages, one start per arm per panel. The two arms used the same model architecture, weights, operators, worker executable, plugin selections, grant, affinity and request policy. The control used the previous decoder. The short panel ran control then candidate, the long panel ran candidate then control. The short case slowed slightly and the long case improved slightly. These observations do not establish a general speedup. [Paired measurements](paired.json) · [Control activations and traces](control)

| 8B service panel | Requests | Control decode tok/s | Candidate decode tok/s | Control request tok/s | Candidate request tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 42 | 218.761 | 218.477 | 189.250 | 188.944 |
| Long | 64 | 112.541 | 112.554 | 105.654 | 105.670 |

The offline SDK also reproduced the previous 42 combinations of prompt and output cap. Confirmed tokens, phase sequences and proposal counts matched at caps 1, 2 and 9. [SDK results](sdk.json)

## Mixed workloads

Two fresh starts ran speech recognition, embeddings, decision and generation concurrently on the same GPU. Each role received 12 requests across the two starts. All matched their isolated references and every speech request met its 120 ms target. The model grants stayed fixed through cancellation and subsequent dispatch. Compared with the previous two control starts for the same profiles, speech P95 went from 35.07 to 32.32 ms, embedding from 12.07 to 12.16 ms, decision from 12.37 to 11.62 ms and generation from 371.90 to 368.57 ms. Active generation throughput went from 363.52 to 363.19 tokens/s. This workload uses the package's MTP decoder. [Device runs](mixed.json.gz) · [Comparisons](mixed-summary.json)

On the physical Intel NPU, the SDK and shared service reproduced the reference three-step denoiser within the fixture's 0.002 tolerance, with measured device busy increments of 5,116 and 4,899 microseconds. A paused input resumed to the same result. The 3B Omni package reproduced the archived image, audio and combined token sequences and the overlapping image/audio calls on one instance. [NPU execution](npu.json) · [Omni activation and outputs](omni.json)

Four CUDA starts compared opaque and stage-bound execution with simultaneous diffusion and speech. Each start completed 144 denoising steps and six audio chunks. The largest recorded chunk response was 69.89 ms. A separate recovery test reused the same request ID after a worker timeout. The replacement retained its 416 MiB grant, returned the correct result and released the grant on stop. [Diffusion and speech](diffusion-audio.json.gz) · [Worker replacement](fixed-owner.json)

## Frozen generation gate

All 388 service requests across three models and two output budgets reproduced the frozen sequences. The candidate reached 2 of 12 previous throughput maxima. Each rate is compared with the best compatible archived run for that workload, including this qualification's independent controls. [Rates and historical sources](language.json) · [Traces and activation receipts](language)

| Panel | Requests | Decode tok/s | Difference from best | Request tok/s | Difference from best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 366.851 | -0.303 | 351.604 | -0.400 |
| 08b-short | 48 | 372.669 | -0.691 | 336.336 | -0.845 |
| 4b-long | 64 | 124.730 | -0.001 | 119.639 | -0.008 |
| 4b-short | 42 | 249.836 | -0.342 | 219.127 | -0.374 |
| 8b-long | 64 | 112.554 | +0.005 | 105.670 | +0.011 |
| 8b-short | 42 | 218.477 | -0.284 | 188.944 | -0.306 |

The Rust workspace passed 210 tests and the SDK-only configuration passed 22. The activation, stage entrypoint and result encoder suites passed 15 tests. The optional DSpark reference suite passed 12.
