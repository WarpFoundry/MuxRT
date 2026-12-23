# Encoder shape providers and peak profile ownership

A Python encoder release exposes an optional shape selection slot. The resolver checks its dependency on the normalized encoder forward. The worker imports the selected entrypoint, captures its declared graphs and holds their static buffers in the activation. Each forward calls this implementation in the model process. The scheduler continues to grant ordinary worker turns. Releases can supply another shape policy or keep their existing forward. [Package declaration](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#python-stage-implementations) · [Worker binding](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_stage_worker.py)

## Two shape policies on one GPU

The BGE package previously captured a short-input envelope of four rows and 32 tokens. Two new releases each declared extra shapes of 1×32, 3×32, 1×128 and 4×128. Both retained the separate long-input row-turn stage. The smallest-cover provider chooses the graph with the least padded area that fits the input. The exact-shape provider keeps the original short-input envelope, captures only additional shapes outside it, and requires an exact match to use one of those additional graphs.

On an RTX 5060 Ti, the async allocator control took 803 µs for its three-text input and 797 µs for one short text, including host consumption. Smallest-cover took 716 and 484 µs respectively. Exact-shape took 810 and 800 µs for the same inputs. These are medians of 100 timed calls in a resident worker. All checked vectors were within 9.32e-8 maximum absolute error of eager execution. Transfer counts covered every selected graph, including padding, and an uncovered input used eager execution. [Per-call times, shapes and transfer counts](stage-replays.json.gz)

Each final service configuration ran twice on controller `27760b80`. Each start timed 40 requests for each of nine inputs, then checked all nine full responses through a separate offline SDK activation. For smallest-cover, four of the nine full response hashes differed from the control. For exact-shape, all nine matched on both starts. The table gives the two per-start end-to-end medians in milliseconds. [All samples, output hashes and binding receipts](service.json.gz) · [All nine case medians](service-summary.json)

| Input | Original envelope | Smallest-cover | Original envelope plus exact shapes |
| --- | ---: | ---: | ---: |
| Three short texts | 2.77 / 2.87 | 2.70 / 2.62 | 2.81 / 2.74 |
| One short text | 2.29 / 2.37 | 2.00 / 1.71 | 2.31 / 2.26 |
| Four rows of 128 tokens | 4.48 / 4.52 | 4.33 / 4.14 | 4.29 / 4.31 |

An invalid release requested more rows than its declared input envelope. The service rejected its activation while a second release of the same logical model continued to return identical vectors from the same worker PID. Its 1,824 MiB device grant and 1,088 MiB host grant stayed in place. The physical Intel NPU denoiser independently confirmed 145 MiB of host-domain memory and reproduced the same latent through its external provider and offline SDK. [Failed activation and surviving grant](activation.json) · [NPU activity and SDK output](npu-denoiser.json)

## Identifying the implementation that measured the peak

The managed worker's session driver and CUDA sampler participate in the measurement. The host now fingerprints both when it identifies the calibration environment. The probe walks a module's search locations without executing parent package initializers, including parents that use Python namespace packages. Package-owned ABI workers can declare their sampling dependencies explicitly.

In a real CUDA service test, only the installed sampler changed. Its test implementation held one byte of device scratch in the first two starts and 64 MiB in the following two. The model and plan stayed identical. The previous implementation reused a two-byte tensor observation for the larger sampler. The fixed implementation measured 67,108,865 bytes on the third start and reused that new measurement on the fourth. These are tensor bytes in the diagnostic model, distinct from its full process grant. A separate regression changed timestamp-valid bytecode for an installed dependency. [Bytecode and peak changes](bytecode.json) [Before and after](sampler.json) · [Final executable](sampler-final.json) · [Calibration fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/installed_stage_profile.py)

## End-to-end acceptance

Each final configuration ran twice with six coincident arrivals per task on one GPU. The input schedule, priorities, grants and controller digest matched. The table reports per-start P95 scheduled-to-completion latency in milliseconds and active generation tokens/s. Every speech chunk met its 120 ms target and cancellation preserved each fixed grant. The speech transcript and tokens, decision output and generation tokens matched. The exact-shape provider returned identical embedding vectors. The maximum absolute difference for smallest-cover was 9.32e-8. The historical comparison now also verifies final transcript text and any embedding metadata before recording timings.

| Package | Speech ms | Generation ms | Embedding ms | Decision ms | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 38.12 / 36.82 | 372.78 / 371.97 | 12.88 / 9.63 | 12.48 / 9.89 | 359.67 / 362.22 |
| Smallest-cover | 30.36 / 35.93 | 367.56 / 371.69 | 9.48 / 12.36 | 9.63 / 12.67 | 362.45 / 362.03 |
| Original plus exact shapes | 37.14 / 36.23 | 371.40 / 370.41 | 12.55 / 13.49 | 11.04 / 9.09 | 360.66 / 362.72 |

Across 120 preceding matched starts, none of the five historical records was reached. In the two control starts, the median embedding dispatch lasted 2.14–2.17 ms longer than the worker's timed step. That interval includes IPC, result encoding and decoding, and process scheduling. Its individual components were not measured in this replay. [Per-start results and historical sources](mixed-summary.json) · [Raw mixed runs including screening](mixed.json.gz) · [Isolated screening results](service-screen.json.gz)

The final controller replayed 388 requests across the six frozen 0.8B, 4B and 8B short and long language panels. Every output token matched. All twelve measured rates stayed below their prior highs, by 0.03–0.38%. The preceding build also matched all 388 requests and reached zero of twelve preceding highs. Changes to the BGE release do not participate in these language workloads. [Final throughput comparisons](language-report.json) · [Final traces and activation receipts](language) · [Screening comparison](screen-report.json) · [Screening traces](screen)

The Rust workspace passed 180 tests and the scheduler-free build passed 20. The Python tests for stage entrypoints, runner binding, namespace lookup, shape selection and contention reporting passed 18 cases.

## Reproduction

Start with the resident BGE worker and compatible architecture from the [encoder graph qualification](../embedding-graph-io/README.md#reproduction). For the control, omit the extra shapes. For each candidate, pass the same extra shapes and select either policy. The model package builder includes the chosen implementation and declares its dependency. The MTP worker interpreter used in this suite has the BGE dependencies installed.

```sh
python3 -m replays.benchmarks.stage_composition.embedding_package \
  "$source" "$release" "$architecture" --shape 4 32 --row-shape 4 352 \
  --cls-min-positions 2048 --shared-tokenizer --yield-after-prepare \
  --extra-shape 1 32 --extra-shape 3 32 --extra-shape 1 128 --extra-shape 4 128 \
  --shape-policy exact
python3 -m replays.benchmarks.stage_composition.embedding_latency \
  "$release" "$worker" target/release/muxrt service.json --extended-shapes \
  --repeats 40 --sdk target/release/examples/stream_input
PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync "$worker" -m \
  replays.benchmarks.stage_composition.embedding_graph_replay "$release" replay.json --exact-shapes
python3 -m replays.benchmarks.stage_composition.embedding_shape_activation \
  "$release" "$worker" target/release/muxrt activation.json
python3 -m replays.runtime.installed_stage_profile \
  "$profile_worker" target/release/muxrt profile.json --change-sampler
```

Use a profiling interpreter that preserves the fixture's PYTHONPATH. Omit `--exact-shapes` for smallest-cover. Short and long language panels use the frozen deployment and exact-sequence checks from the [preceding qualification](../ready-routes/README.md). The four-model replay uses six coincident arrivals per role with unchanged inputs, priorities, CPU affinity and fixed grants.
