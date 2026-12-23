# Batch selection with unrelated deadline traffic

A request already admitted individually can move to a wider batch only when another compatible request is available. Candidate `178cf09` computes foreign deadline margins when the machine scheduler examines the first possible addition. The selected width, window, execution tier and measured time still reach the normal receipt path. The worker receives a separate turn budget for single dispatches. The regression queues an urgent incompatible task after the first row takes the device, checks its deadline budget and observes the urgent task run before the original session resumes. [Batch selection](../../../../../src/platform/crates/dispatch/src/queue/batching.rs) · [Regression](../../../../../src/platform/crates/dispatch/tests/admission.rs)

The candidate improved batch selection and the denoising crossover. All four P95 latencies increased on the shared GPU. Commit `cfbc75e` restored the prior implementation on the default path. The benchmark, deadline regression and optional diagnostic tracing remain available.

## Cost of choosing a batch

The CPU benchmark starts each sample with a freshly admitted first row. The second model queues requests on the same device with five-minute deadlines. The optional compatible sibling runs in the two-row batch. Each cell is the median of four per-start medians on CPU 3, with 25 warmups and 201 measurements per case. Setup and worker execution fall outside the timed interval. Reproduce with `cargo bench --locked -p dispatch --bench batch_forecast`. [Raw samples](selection.json.gz)

| Timed requests for the other model | Compatible sibling | Before (ns) | After (ns) |
| ---: | --- | ---: | ---: |
| 0 | no | 176 | 88 |
| 0 | yes | 434 | 380 |
| 8 | no | 2810 | 170 |
| 8 | yes | 3128 | 2906 |
| 64 | no | 19996 | 671 |
| 64 | yes | 20134 | 19328 |

## CUDA and NPU execution

The CUDA regression used a small latent denoiser with package-selected stage bindings. Four starts per executable ran in ABBA and BAAB order. Each build served 640 measured requests through the public socket. The control took 2.53 ms at P50 and 6.64 ms at P95. The candidate took 2.02 and 3.97 ms. Outputs, bindings and fixed grants matched across starts. See the per-start distributions for run-to-run spread. [Raw traces](diffusion.json.gz) · [Latency distributions](diffusion-summary.json) · [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/diffusion_batches.py)

On the Intel NPU the first width-two grant served 12 wide dispatches. After returning 1 MiB and reacquiring its grant, the instance served 11 more. Rejection of a broken graph preserved the 2 MiB base allocation and its ability to run single rows. [NPU receipts](npu.json)

## Four-model GPU crossover

Two crossovers in ABBA and BAAB order used the interactive scheduler, fixed grants, the same model releases and 24 synchronized arrivals per role per build. End-to-end P95 runs from planned arrival to reply. Of the four model plans, the embedding package declares a batch width of four. The other three use individual dispatches. [Raw traces](mixed.json.gz) · [Pooled and per-start results](mixed-summary.json)

| Role | Before P95 (ms) | After P95 (ms) |
| --- | ---: | ---: |
| asr | 34.73 | 36.86 |
| decision | 10.22 | 12.39 |
| embedding | 12.18 | 12.56 |
| generation | 370.11 | 372.09 |

The candidate missed 0 audio deadlines. Its final start reached 0/5 historical bests across 394 matching starts. At decision P95 the candidate waited 8.72 ms before first dispatch. This overlapped generation prefill for 5.96 ms and embedding for 2.68 ms. The control waited 5.72 ms, overlapping ASR for 1.89 ms and embedding for 3.72 ms. In the candidate run, generation was dispatched 0.79 ms before the service accepted the decision. Both P95 decision samples had the same scheduled arrival time. This identifies the observed device occupants. The cause of the different ordering remains open. [Historical rates](mixed-history.json)

The 0.8B, 4B and 8B language panels reproduced 388 frozen token sequences. The six decode and six client throughput rates reached 0/12 historical bests. [Language rates](language.json) · [Service receipts](language)

## Where solo language requests spent time

Each short panel was sorted by input length after taking the first repeat of each prompt. Six evenly spaced prompts per model were replayed with the same worker and fixed grant. The worker reported its step and combined-open intervals. The scheduler reported each dispatch and receipt on one host clock. The table gives the pooled share of client wall time inside worker callbacks and two medians over six requests. Time outside callbacks includes transport, scheduling, serialization and client work. Scheduling gaps cover only the interval from a receipt to the next dispatch for the same request. All 18 outputs matched their frozen tokens. The full throughput panels ran separately with tracing disabled. [Raw traces, receipts and request-level breakdown](diagnostic)

| Model | Inside callbacks | Outside callbacks (ms/request) | Between turns (ms/request) |
| --- | ---: | ---: | ---: |
| 0.8B | 98.88% | 2.039 | 0.018 |
| 4B | 99.43% | 1.727 | 0.000 |
| 8B | 99.40% | 1.993 | 0.025 |

The restored release binary matched the control SHA-256 byte for byte. Both the candidate and the restored tree passed 206 Rust workspace tests and 11 SDK library tests with default features disabled. [Build identities](verification.json)
