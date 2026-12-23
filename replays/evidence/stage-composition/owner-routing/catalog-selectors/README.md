# Catalog size, routing costs and model execution

The service builds its release-probe index once for the deployment. The dispatcher rejects unrelated model selectors and session owners before checking device conditions. Each surviving plan still goes through its request, device, memory and recovery checks. The SDK and worker ABI use their existing request and activation protocols. [Architecture](../../../../../docs/multi-model-execution.md) · [Service index](../../../../../src/platform/crates/host/src/service/startup.rs) · [Dispatcher eligibility](../../../../../src/platform/crates/dispatch/src/queue/routing.rs)

## Service latency versus catalog size

Each start loaded one CPU package with a three-step request. The other catalog entries described eligible hardware and offered the same task under different model names. The client named the resident model. The benchmark measured client start to the first package step, and client start to the terminal reply, using the same monotonic clock. Each arm includes four independent starts and 161 measured requests per catalog size per start after 20 warmups. The arms alternated in ABBA BAAB order on CPUs 12–15. The final series held the hardware benchmark lock across the entire crossover. The table reports pooled median / nearest-rank P95 in microseconds. [Serial samples](cpu-serial.json.gz) · [First crossover](cpu-initial.json.gz) · [Second crossover](cpu-qualification.json.gz)

| Catalog plans | Previous first step | Release first step | Previous end-to-end | Release end-to-end |
|---:|---:|---:|---:|---:|
| 1 | 32.67 / 83.87 | 33.58 / 87.10 | 82.99 / 204.94 | 85.83 / 220.62 |
| 128 | 41.47 / 82.87 | 34.91 / 83.75 | 91.58 / 184.28 | 86.28 / 208.59 |
| 512 | 67.71 / 84.48 | 38.48 / 63.45 | 117.10 / 145.67 | 88.29 / 145.77 |

The earlier overlapping benchmark runs are included to show variation in the tails. In the second crossover the one-plan end-to-end P95 increased. These experiments use a single resident instance with many catalog entries. Four real models share the accelerator in the separate replay below. [Statistics for every crossover](summary.json)

## Frozen language workloads

All rows matched their archived input IDs, token IDs, request policy, plan revision, plugin warmups, bindings and fixed grant. Rates pool output tokens and elapsed seconds. Decode omits the first token. The default service CPU placement and the original worker affinity were used for the final release. The reference for each metric is the greatest eligible prior observation at the original placement, including the earlier starts from this experiment. The summary also records maxima across both service CPU placements. Wall time includes client and service transport. The actor interval includes worker communication and model execution. This interval includes device synchronization and host work. Service timing fields were read from the returned response after the client timer stopped. [Earlier frozen panels](../../mixed/embedding-row-turns/prepared-inputs/README.md) · [Per-run receipts and rates](summary.json)

| Panel | Requests | Decode tok/s | Request tok/s | Decode vs high | Request vs high | Actor share of request time |
|---|---:|---:|---:|---:|---:|---:|
| [08b-long](language/08b-long-receipt.json) | 128 | 359.89 | 345.08 | -0.048% | -0.076% | 99.67% |
| [08b-short](language/08b-short-receipt.json) | 48 | 365.52 | 330.32 | -0.209% | -0.332% | 99.35% |
| [4b-long](language/4b-long-receipt.json) | 64 | 123.96 | 118.87 | -0.095% | -0.091% | 99.85% |
| [4b-short](language/4b-short-receipt.json) | 42 | 248.27 | 217.67 | -0.201% | -0.149% | 99.59% |
| [8b-long](language/8b-long-receipt.json) | 64 | 111.48 | 98.29 | -0.126% | -0.401% | 99.86% |
| [8b-short](language/8b-short-receipt.json) | 42 | 215.80 | 186.88 | -0.112% | -0.107% | 99.66% |

Three initial short panels also exercised the previous controller with only its service process tree initially limited to CPUs 8–11. The worker restored and verified its configured CPUs 0–7 in each run. This one-start comparison gave different directions across models. The deployment default remains unchanged. Each archive contains the original trace and matching digest receipt. [Original placement](language-previous.tar.gz) · [Separate service CPUs](language-isolated.tar.gz) · [First integration build](language-indexed.tar.gz)

## Time inside the worker step

Instrumented short-panel requests enabled worker clocks and service tracing. Worker step time starts after command parsing and excludes final pool sampling, response encoding and transport. A first dispatch can also include the separate session-open command. Each trace reproduced the ordinary request tokens and grants. These instrumented requests are excluded from historical throughput qualification. [Durations for each dispatch](worker-steps.json.gz)

| Panel | Requests | Dispatches | Worker step share of client wall time |
|---|---:|---:|---:|
| 08b-short | 48 | 99 | 98.88% |
| 4b-short | 42 | 48 | 99.41% |
| 8b-short | 42 | 87 | 99.35% |

To reproduce these diagnostics pass both `--trace-worker-steps` and `--record-service-times` to the panel driver. The host-side step includes package CPU work and any accelerator synchronization performed by the implementation.

## Simultaneous requests on CUDA

Whisper, BGE, MTP generation and a decision projection shared the device with the existing packages, bindings, fixed grants, prompts, embeddings and waveform. Every output matched its isolated control. The returned audio was also checked against one-shot transcription. Two starts per arm used the previous/indexed/indexed/previous sequence. A final fresh start ran the rebuilt release. Times below are median / nearest-rank P95 in milliseconds. P95 equals the slowest observation for 12 or 6 samples per role. [Paired traces](mixed.json.gz) · [Final release start](mixed-release.json.gz)

| Role | Previous | Indexed | Final release |
|---|---:|---:|---:|
| decision | 4.57 / 10.15 | 1.97 / 10.57 | 4.73 / 8.83 |
| embedding | 16.15 / 21.81 | 15.21 / 21.65 | 17.31 / 19.87 |
| generation | 370.18 / 403.54 | 372.84 / 402.11 | 367.78 / 401.74 |
| audio | 29.72 / 62.15 | 31.47 / 60.72 | 30.65 / 61.84 |

## Independent package and device checks

The Intel NPU classifier ran four starts per arm, in ABBA then BAAB order, with 64 warmups followed by 301 measured requests per start. The native worker, compiled graph, workload, CPU set and SDK were identical. Previous and release median / P95 latencies were 1652.46 / 2089.22 and 1568.48 / 2025.63 µs. The median increased in the first crossover and decreased in the reversed crossover. Both returned class 3 and recorded device activity. [Crossover](npu-crossover.json.gz) · [Independent release start](npu.json.gz)

The HTTP registry replay installed a compatible release, then offered an update with an unbound required stage. Only the index was fetched on the second load. The previous release produced the same vector. A separate timeout and restart reused the same model and request ID, returned 14 then 18, and released the replacement's fixed grant on stop. The pruned W8 package reproduced the archived chat and top-128 outputs. Its five warm chat requests had a median of 317.86 ms. [Cloud selection](cloud.json.gz) · [Late worker reply](replacement.json.gz) · [Pruned INT8](pruned.json.gz)

The multimodal package reproduced its archived text for image, audio and joint input and matched isolated results with overlapping requests. Across two DDIM bindings and 38 seed/schedule pairs, all 160 single and concurrent image results matched their archived digests. [Omni](omni.json.gz) · [Diffusion](images.json.gz)

## Reproduction

Run the catalog comparison with the same warm service, CPU list and per-start arguments for each binary. Use catalog sizes 1, 128 and 512. Reverse the size order on alternate starts. The benchmark emits request times and first-step samples for every role. [Benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/benchmark.py)

```sh
taskset -c 12-15 python3 replays/benchmarks/scheduler_ticks/benchmark.py \
  --muxrt "$BINARY" --steps 3 --warmups 20 --requests 161 \
  --plans "$PLANS" --output "$RESULT"
```

For the language replay use the preceding frozen reference, deployment and output limits, pass the original explicit stops, and add `--record-service-times`. For the mixed workload use the preceding prepared-input qualification settings. The release and initial indexed executable have identical machine code in the ELF .text section. Their full-file SHA-256 digests and the section digest appear in the summary. [Panel driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) · [Mixed replay configuration](../../mixed/embedding-row-turns/prepared-inputs/README.md#reproduction)
