# Session-owned draft inputs and per-pass route costs

## Machine scheduling

The dispatcher computes a route's acquisition class and execution estimate once during each ranking. A pair uses a single comparison. Larger candidate sets reuse the computed keys in a stable sort. The next admission pass reads current costs again. Run the CPU-only probe with `cargo bench --locked -p dispatch --bench route_profiles`. An occupied queue had one waiting request with equally eligible profiles. Costs tied at several catalog positions. After the first request finished, both implementations selected the same earliest plan at the minimum cost.

The controller probe used CPU 18. Each figure is the median of two starts in control/candidate/candidate/control order. Each start timed 10,000 scheduling passes with the ordinary interactive policy. A separate instrumented policy counted evaluations outside the timing loop. [Timing and selection records](route-costs.json)

| Eligible profiles | Cost evaluations before | Cost evaluations after | Prior poll, µs | Current poll, µs |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 2 | 2 | 0.28 | 0.28 |
| 8 | 42 | 8 | 1.20 | 0.89 |
| 16 | 146 | 16 | 3.03 | 1.64 |
| 32 | 348 | 32 | 6.70 | 3.37 |
| 64 | 816 | 64 | 15.00 | 6.64 |

## Worker and decoder

The DSpark runner stores the confirmed anchor in the session's own draft input tensor before yielding. Linear and tree verification consume that same row on the next round. The verifier can reuse its prediction buffers while the session is suspended. Independent reference tests overwrite graph outputs between rounds and check the next draft input on both the main and sibling paths.

When the package verifier can finish from the anchor and the request allows two tokens, the runner omits prefill draft hidden states and draft-cache initialization. Prefill still yields and the second token still uses the target verifier. A release that has no prefix verifier keeps its prior execution contract. The controller continues to receive the same phases and output counts.

On 14 distinct frozen Qwen3-8B prompts, median incremental CUDA pool peak during prefill fell from 38.286 to 19.161 MiB. Median live growth at the prefill boundary fell from 12.938 to 10.126 MiB. Both profiles had a 15,360 MiB fixed CUDA grant. The separate instrumentation run synchronized the device at each boundary, reset the high-water counter and sampled the worker's actual private asynchronous allocator. Latency measurements used uninstrumented packages. Two-token request latency was 80.364 ms before and 80.357 ms after, pooled across two starts per arm. The small difference does not establish an end-to-end speed gain. [Per-prompt pool counters](pool.json) · [Pool sampler](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/dspark_prefill_memory.py) · [Counterbalanced requests](short-requests.json.gz)

Control and candidate package manifests were identical. All release files except the decoder shared their inodes. The paired panels ran under the same controller, fixed grants, placement and stage selections. The 8B short panel's decode/request rates went from 218.287/188.792 to 218.473/188.917 tokens/s. The long panel went from 112.446/105.554 to 112.423/105.558. Each arm ran once per panel. The 8B SDK replay also checked 42 requests spanning output caps of one, two and nine tokens. [Paired rates](paired-rates.json) · [SDK outputs](sdk-8b.json)

## Whole-release qualification

The release build ran the frozen short and long MTP, XPress and DSpark workloads for 0.8B, 4B and 8B. The expected 8B revisions were calculated independently from the candidate packages. Historical bindings, grants, CPU affinity, task, token limits and stop policies were enforced. All 388 output sequences matched. This run reached 0 of the 12 matched historical throughput maxima. The strict performance gate remains open. [Throughput and matched archive highs](language.json) · [Traces and launch receipts](qualified)

The four-role GPU replay used 12 arrivals per role and two independent starts. All outputs matched the previous reference, the grants remained fixed, cancellation passed and the audio deadline had zero misses. P95 for speech, generation, embedding and decision was 38.90, 372.51, 13.71 and 13.40 ms. The preceding two-start run measured 35.09, 370.23, 8.32 and 8.23 ms. These were single-route model requests. The 64-profile CPU result measures a different scheduling workload. The three-step Intel NPU denoiser produced matching SDK and service output. Omni matched the archived image, audio and combined token sequences and the overlapping image/audio run matched the isolated results. The Rust workspace passed 210 tests, the standalone SDK configuration passed 22 and the optional DSpark reference suite passed ten. [GPU results](mixed-summary.json) · [NPU receipts](npu.json) · [Omni outputs](omni.json)
