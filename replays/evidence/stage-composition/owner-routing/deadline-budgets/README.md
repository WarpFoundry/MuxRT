# Deadline routing and model-owned prefill boundaries

An admitted session retains its worker. Deadline forecasts and turn budgets now narrow the search to that worker, a parked session's owner, or the explicitly requested plan. An unconstrained open still considers every eligible deployment. All paths apply the same eligibility check. A separate admission regression covers a failed release followed by a fixed alternative that cannot fit. [Route selection](../../../../../src/platform/crates/dispatch/src/queue/routing.rs) · [Budget calculation](../../../../../src/platform/crates/dispatch/src/queue/deadlines.rs)

## Host timing

The standalone dispatcher had one active request and one timed competitor on the same compute queue. Each result is the median of two process means (5,000 budget calculations after 100 warmups per case, CPU 15). The original and updated executables ran in ABBA order. The bound case used an appended stream input with an unknown response tail. Its budget was zero. The pinned and unconstrained opens retained their 42 ms slice throughout. This times the host calculation only. [Benchmark](../../../../benchmarks/scheduler_ticks/deadline_routes.rs) · [Raw results](budget-trials.json)

| Plans | Competitor | Original µs | Updated µs |
| ---: | --- | ---: | ---: |
| 4 | pinned | 0.347 | 0.268 |
| 4 | bound | 0.198 | 0.177 |
| 4 | unconstrained | 0.304 | 0.296 |
| 128 | pinned | 2.578 | 0.305 |
| 128 | bound | 1.108 | 0.178 |
| 128 | unconstrained | 2.601 | 2.318 |
| 512 | pinned | 12.445 | 0.325 |
| 512 | bound | 3.903 | 0.176 |
| 512 | unconstrained | 10.150 | 9.656 |

## Package experiment on CUDA

The four-model reference already uses a captured first-layer MLP on its 93-token prefill shape. The exact-shape variant prepares position indices and default text rotary embeddings once per captured shape. The prefix variant prepares one table up to the largest captured width and borrows a leading slice for shorter single-row prompts. Each session owns its hidden states, attention mask, KV and recurrent state. Other RoPE configurations and unsupported shapes use the original construction. These are external package selections. Both preserve the stage and yield protocol.

The first cooperative boundary was measured with a waiting peer under the CUDA async allocator. Columns give median microseconds from the first budgeted step to the synchronized first-layer handoff, with 80 samples per column. The middle input reverses the first prompt. The first four starts test the exact-shape provider in ABBA order. The prefix starts are an additional screen. [Raw timings](turns.json.gz) · [Timing harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/prefill_first_turn.py)

| Start | 93 tokens | 93 reversed | 92 tokens |
| --- | ---: | ---: | ---: |
| generator-a | 1053 | 1061 | 1109 |
| positions-a | 935 | 941 | 1125 |
| positions-b | 933 | 941 | 1124 |
| generator-b | 1038 | 1040 | 1093 |
| prefix-a | 944 | 951 | 1007 |
| prefix-b | 932 | 938 | 989 |

Against whole prefill, the exact-shape provider reproduced 50 tensors per session and final tokens on four interleaved cases. The prefix provider also tested lengths 92 and 94 around the table boundary. These comparisons include hidden states and attention, convolution and recurrent cache tensors. Both tests released a partially advanced cursor. [Exact-shape verification](positions-states.json.gz) · [Prefix verification](prefix-states.json.gz)

## Concurrent GPU service

All starts used the same coincident arrivals, fixed grants, worker CPU sets, device, six arrivals per role and 42 ms turn budget. Control and current A/B use identical package revisions. Generator, positions and prefix starts compare prefill providers. The raw traces include the executable digest for every start. All generated sequences, embeddings, decisions and speech outputs matched. Each P95 is the slowest arrival for that role. Historical columns contain per-metric bests from 155 matched starts through `fba8a62`. [Timing and queue overlap](mixed-history.json) · [Raw service traces](mixed.json.gz)

| Start | Generation active tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior best per metric | 366.54 | 29.23 | 364.82 | 6.26 | 4.58 |
| control-a | 361.09 | 36.51 | 371.28 | 13.48 | 13.81 |
| control-b | 363.42 | 32.90 | 368.13 | 8.77 | 9.14 |
| current-a | 363.54 | 38.39 | 372.50 | 10.82 | 7.92 |
| current-b | 362.12 | 36.28 | 371.19 | 12.37 | 10.24 |
| generator-1 | 361.30 | 37.93 | 373.13 | 13.98 | 10.58 |
| generator-2 | 363.43 | 33.21 | 368.09 | 10.72 | 11.44 |
| positions-1 | 361.64 | 34.95 | 370.63 | 15.36 | 10.53 |
| positions-2 | 360.68 | 39.59 | 374.36 | 12.98 | 8.81 |
| prefix-1 | 361.63 | 36.76 | 372.56 | 11.96 | 8.93 |
| prefix-2 | 360.97 | 33.02 | 368.54 | 11.59 | 9.29 |

The original first-layer handoff took 1.038–1.053 ms on the normal 93-token prompt and 1.093–1.109 ms on the 92-token prompt. The prefix provider took 0.932–0.944 and 0.989–1.007 ms. In the paired package runs, the slowest decisions took 10.58 and 11.44 ms on the reference and 8.93 and 9.29 ms on the prefix provider. Generation throughput was lower on both prefix starts. None of the ten service starts matched a previous contention record.

The prefix variant is installed locally as the optional deployment `qwen35-08b-mtp-interactive-position-table.json`. Four independent 48-request GPU service runs verified the same input and output sequences. The last run loaded the installed package and confirmed its release identity. [Service traces and receipts](provider-panels)

| Interactive prefill package | Decode tok/s | End-to-end tok/s |
| --- | ---: | ---: |
| generator | 372.25 | 335.99 |
| positions | 372.17 | 335.41 |
| prefix | 372.19 | 335.90 |
| installed | 372.37 | 336.28 |

## Frozen language workloads

The final executable reproduced all 388 token sequences. The 8B short and 4B long releases include the preceding qualification's shape probes. The other four deployments use their original selected releases. Each rate is compared with the historical maximum with the same outputs, request policy, model and device. The final build reached 0 of twelve. [All rates and historical sources](language-report.json) · [Frozen traces and activation receipts](language)

| Panel | Requests | Decode tok/s | Previous high | End-to-end tok/s | Previous high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 366.613 | 367.154 | 351.244 | 352.005 |
| 08b-short | 48 | 372.695 | 373.291 | 336.130 | 337.126 |
| 4b-long | 64 | 124.663 | 124.725 | 119.553 | 119.611 |
| 4b-short | 42 | 250.034 | 250.159 | 219.137 | 219.456 |
| 8b-long | 64 | 112.250 | 112.267 | 105.390 | 105.418 |
| 8b-short | 42 | 217.757 | 217.840 | 188.473 | 188.559 |

## Fixed admission and NPU

In a real service call, the first release failed its digest check. A healthy diffusion worker already held 145 MiB on the NPU's host-memory domain. The remaining candidate needed 145 MiB with only 100 MiB available. The scheduler excluded the failed artifact from this request and returned a 45 MiB shortfall. The healthy worker retained its grant and returned the reference latent. The Rust regression first failed because the dispatcher produced zero denials, then passed after the correction. [Service result](npu-denial.json) · [Separate plugin activation failure](npu-isolation.json) · [Regression](../../../../../src/platform/crates/dispatch/tests/admission.rs)

The healthy NPU release also reproduced guided output through the service and offline SDK. [Activation and fixed backing](npu-ready.json)

The final executable digest is `b167ec1f32551a87ec0a5b4bb2c7622b2ba53b79e57e40c8d152cb4d077fa7a2`. The workspace passed 184 Rust tests. To repeat the CPU test, use `cargo bench -p dispatch --bench deadline_routes`. To repeat the package experiment, build the CUDA fixed-backed feed-forward reference according to the [backing qualification](../../plugin-boundaries/memory-backings/README.md), then apply the [exact-shape](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/deadline-budgets/positions.patch.gz) or [prefix](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/owner-routing/deadline-budgets/prefix.patch.gz) patch to an independent copy. The [interleaved state replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/composed_prefill_states.py) supports `--urgent-layer-handoff --neighbor-lengths`.
