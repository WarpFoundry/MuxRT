# Worker deadlines, activation and result encoding

The dispatcher owns the deadline of a request waiting on another model. The instance translates that deadline into the negotiated worker protocol. The model package decides how much work fits before its next safe point. Profile and plugin selection finish before requests enter this path. [Layer diagram](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#how-a-package-reaches-the-device) · [Build identities](builds.json)

## Delayed worker command

The public service sent a continuation to an already open session while another request was waiting. A worker shim held that command for 80 ms before entering the model. On the previous host, the model used the original 874.68 and 877.12 ms allowances. With a negotiated monotonic deadline, the model received 795.07 and 797.20 ms from initial allowances of 875.23 and 877.39 ms. This charges time lost before dispatch reaches model code. The package still decides where execution can yield. A time slice without a competing request begins at model entry.

The raw-worker regression covers four feature and clock combinations with and without a competitor. The wire format for existing workers is preserved. The service and SDK exercise the regular model entry point. [Controlled crossover](clock.json) · [Service and SDK test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/step_budget.py) · [Wire negotiation](../../../../../src/platform/crates/host/src/worker/command.rs)

Managed packages register callbacks with their activation. A package-owned Python ABI worker can expose the callbacks directly, including extra legacy exports. A missing or noncallable declared probe now rejects that worker's load before replacing the current activation. Both a plain runner and a runner with a device receipt retained the previous callback on failure. A separate hardware replay timed out a CUDA worker and verified the replacement's grant, provider and later output. [Activation regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py) · [CUDA replacement](fixed-replacement.json)

## Dense numeric transport plugin

The installed encoder checks for exact built-in float arrays before using its binary64 serializer. The change removes a Python generator iteration per element. Four CPU starts used the same frozen payload in A–B–B–A order, with 301 measured requests per task per start on CPUs 12–15. For the 1,536-float response, encoding alone changed from 99.31 to 87.35 µs median. Scheduled service work changed from 170.66 to 158.22 µs. The CPU measurement used pydantic-core 2.50.5. The model environment passed three numeric fidelity and row-isolation tests with 2.50.4. [All samples](encoder.json.gz) · [CPU harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/worker_frames.py)

The GPU crossover changed the installed encoder in isolated copies of the worker environment. The two four-start test orders were A–B–B–A and B–A–A–B. Each start issued four warmup requests and 24 measured requests per shape. Both orders reduced median service latency on all nine shapes. Pooled medians across all eight starts are below. The revision, grant, stage bindings and response digests matched throughout. A separate run with the ordinary worker launcher also checked all nine outputs through the offline SDK. [GPU samples and receipts](embedding.json.gz) · [Input definitions and service harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_latency.py)

| Ordered input case | Previous median, ms | Updated median, ms |
| --- | ---: | ---: |
| Reference texts | 2.75 | 2.63 |
| One short sentence | 2.10 | 1.84 |
| Reference texts reversed | 2.66 | 2.50 |
| One repeated phrase | 2.38 | 2.09 |
| Four 126-character strings | 4.30 | 4.10 |
| Eight 510-character strings | 14.31 | 13.89 |
| Four 510-character strings | 8.61 | 8.18 |
| Eight 254-character strings | 10.43 | 10.10 |
| Eight 253-character strings | 9.72 | 9.54 |

A separate experiment changed how Rust encodes the standalone tick command. With 16 plans and 32 stage-bound no-op steps, pooled service medians across four starts per build were 0.45183 and 0.45223 ms. The shipping controller keeps the existing implementation. [Raw samples](ticks.json.gz) · [Experimental diff](typed-tick.patch)

## Four-model GPU scheduling

Qwen generation, Whisper ASR, BGE embeddings and a decision probe shared the same GPU. Each column below pools two independent starts with six scheduled requests per role per start. The fixed deployment used a 42 ms slice and a 120 ms speech target. Each run retained its grants, reproduced its isolated outputs, checked cancellation and met all audio deadlines. Embedding vectors matched exactly. The final two starts include the readiness callback fix. The final pooled latencies exceeded the first control's. Both final starts missed all five individual historical records across 278 matching earlier starts.

| Metric | Initial control | Deadline change | Encoder change | Final |
| --- | ---: | ---: | ---: | ---: |
| Speech P95, ms | 35.05 | 35.71 | 36.67 | 37.64 |
| Generation P95, ms | 370.16 | 369.44 | 370.59 | 373.31 |
| Embedding P95, ms | 12.12 | 9.10 | 12.71 | 13.44 |
| Decision P95, ms | 12.37 | 9.23 | 13.05 | 13.38 |
| Active generation, tok/s | 361.20 | 363.51 | 362.80 | 360.74 |

In the final decision P95 request, the initial queue wait accounted for 8.85 ms and work after first dispatch for 1.02 ms of the 13.38 ms client interval. The four-role P95s here each use only twelve requests. The experiment isolates the encoder cost more precisely in the dedicated embedding crossover above. Another four-start crossover compared the historical BGE package using standard JSON with the package selecting the numeric encoder, before its implementation changed. The historical package improved speech P95 from 36.78 to 34.43 ms and increased decision P95 from 11.29 to 11.64 ms. [All service traces](mixed.json.gz) · [Per-start and pooled metrics](mixed-summary.json) · [Historical records](mixed-history.json)

## Cross-family qualification

A custom pruned INT8 4B release ran through the ordinary deployment and public service. Six chat outputs and the next-token top-128 IDs, log probabilities and tail matched the frozen reference. The median of five warm chat requests was 318.79 ms against the earlier 323.34 ms. This single start checks compatibility. [Release receipt and results](pruned.json) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/pruned_release.py)

Four concurrent Whisper and CUDA DDIM replays used opaque and stage-selected speech releases. Each completed 48 three-step denoising requests and reproduced the latent and transcript. Between 28 and 34 denoising turns ran during the audio stream. The Omni Thinker reproduced the reference image, audio and combined outputs with independent vision, audio and text bindings. The physical Intel NPU retained its 2 MiB base grant after a wider allocation failed, confirmed a 1 MiB release and successfully ran wide requests again after regrant. These checks preceded the final ABI readiness change. [Speech and diffusion](diffusion.json.gz) · [Omni](omni.json) · [NPU](npu.json)

Before the encoder and readiness changes, all 388 token sequences matched on the six Qwen panels. The 8B short decode rate alone reached its previous high. The worst shortfall was 0.49%. These packages do not select the dense numeric encoder. [Intermediate measurements](deadline-language.json) · [Intermediate activation receipts and traces](deadline-language)

The final worker reproduced all 388 reference token sequences. Release revision, device, worker CPU affinity, selected providers and fixed grant matched on each of the six panels. Of the twelve decode and end-to-end throughput measurements, 0 reached the matched historical high. The largest shortfall was 0.20%. The comparison includes the intermediate deadline runs. [Final panel comparison](language.json) · [Final receipts and outputs](language)
