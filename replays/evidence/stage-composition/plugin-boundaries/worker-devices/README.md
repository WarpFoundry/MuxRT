# Device and stage bindings across the four execution layers

A model package can expose multiple stages that select the same provider. Each activation resolves the export once and passes the same callable to each slot. A regression uses a lazy module export that produces a fresh handle at every lookup. The previous SDK failed to load the shared provider. The updated service and SDK both return 12. A separate test exercises an absent export and an unselected module that raises on import. [Stage binding regressions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

The machine controller owns fixed grants and profiling policy. The instance captures the device memory provider selected in its launch environment before loading model code. It imports the implementation only on the first relevant command. A package that changes its process environment during initialization still samples through the original provider. Unmanaged packages can execute with no allocator installed for their device. The offline SDK builds without the dispatcher, and the dispatcher depends only on the common contracts, host state and utility crates. [Layer map](../../../../../docs/repository-layout.md) · [Managed worker regressions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/worker_memory_provider.py)

## Physical backing and calibration

Four CUDA service starts used an independently installed memory provider and the same projection package. The provider allocated one byte of scratch on the first two starts and 64 MiB on the last two. The measured load tensor storage changed from 2 to 67,108,865 bytes. The four sources were measured, cache, measured and cache. Every model output was `[6]`. An initial test interpreter lacked the CUDA bindings required for the fixed pool. The successful run used the local CUDA bindings on the profiling interpreter's module path. [CUDA profile receipts](site-memory.json) · [Service fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/installed_stage_profile.py)

A CUDA worker also timed out while its replacement served a reused request ID. The replacement returned 14, the next request returned 18 and stopping it released the grant. On Intel NPU the compiled denoiser passed its startup cases and returned identical guided results through the service and SDK. Its device provider reported three backed graphs, with a 145 MiB host-domain grant. An alternative that needed 145 MiB with only 100 MiB available was denied. Its healthy sibling continued to serve. [CUDA instance isolation](gpu-retired-worker.json) · [NPU diffusion](npu.json) · [NPU denial](npu-denial.json)

The initial text-only worker environment lacked the image processor. The qualified interpreter included torchvision 0.23.0 and Transformers 5.5.4. The Qwen2.5-Omni-3B Thinker replay exercised image, audio and combined inputs through the same resident worker. Its package bound the text attention provider and a four-token text turn while preserving distinct audio and vision stages. The three outputs reproduced the archived 10, 18 and 11 token sequences. Overlapping image and audio requests reproduced their isolated outputs. [Omni stage receipts and alternating timing pairs](omni.json.gz)

## Cooperative stream delivery

When a competing deadline is active, a worker on the same monotonic clock can open or append and execute the granted step in one exchange. The worker samples the remaining time after the package setup. Tests cover a slow append, a 17 ms cap, a zero remaining budget, and both missing and mismatched clock identities. [Input cases](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/stream_input_turn.py) · [Opening a session under contention](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/scheduler/step_budget.py)

The two ABBA blocks used the same checkout for the Python worker, and two Rust controllers pinned to CPUs 12–15 with the client. A waiting peer shared the owner's one-MiB test domain. Each of eight service starts measured 120 public socket appends per payload after eight warmups. Values are the median of the four per-start medians for each controller. They include client JSON encoding and verify every returned checksum. [All samples](contested-input.json.gz) · [Benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/stream_inputs.py)

| Payload | Previous µs | Updated µs | Latency reduction |
| --- | ---: | ---: | ---: |
| pcm_64k | 406.3 | 372.4 | 8.3% |
| array_16 | 51.8 | 41.1 | 20.6% |
| array_8192 | 635.2 | 628.1 | 1.1% |
| array_65536 | 5299.9 | 5214.0 | 1.6% |

## Frozen language workloads

All 388 generated token sequences matched. The final service reached 0 of 12 previously archived maxima. Each pair gives the final rate followed by the matching historical high, in tokens per second. The archive lookup checks the frozen outputs, generation policy and device. The activation check compares the release, selected stages, CPU affinity and fixed grant before accepting the replay. [Final rates and historical sources](language-report.json) · [Final traces and receipts](language) · [Earlier screen](screen-report.json) · [Screen traces](screen-language)

| Deployment | Requests | Decode, final / high | End-to-end, final / high |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 367.05 / 367.15 | 351.91 / 352.00 |
| 08b-short | 48 | 372.65 / 373.29 | 336.54 / 337.13 |
| 4b-long | 64 | 124.63 / 124.72 | 119.53 / 119.61 |
| 4b-short | 42 | 250.16 / 250.16 | 219.42 / 219.46 |
| 8b-long | 64 | 112.25 / 112.27 | 105.38 / 105.42 |
| 8b-short | 42 | 217.68 / 217.84 | 188.32 / 188.56 |

## Concurrent four-model service

Two starts per controller ran in ABBA order on the same GPU, with identical release revisions, bindings, inputs and fixed grants. Each role had six coincident arrivals. All output checks passed, including exact generated tokens and zero difference in the embedding controls. Each historical column is independently selected from 165 matching archived service starts. [Raw runs](mixed.json.gz) · [Historical records](mixed-history.json)

| Start | Generation tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| previous-a | 361.61 | 35.63 | 370.70 | 12.24 | 12.36 |
| current-a | 362.05 | 33.10 | 370.57 | 11.54 | 11.84 |
| current-b | 362.59 | 35.35 | 370.90 | 13.87 | 9.27 |
| previous-b | 360.76 | 33.03 | 369.14 | 13.46 | 8.86 |
| Historical best | 366.54 | 29.23 | 364.82 | 6.26 | 4.58 |

The filesystem worker sources came from this checkout. The final controller SHA-256 is `dec941b2ee1d1b7c45052b9d727f3860bd027f87fda6179bd4107741232f4758`. The ABBA control was `b167ec1f32551a87ec0a5b4bb2c7622b2ba53b79e57e40c8d152cb4d077fa7a2`. The shipping Rust workspace passed 184 tests and the SDK-only configuration passed 20. The full rate gate remains open. [Summary](summary.json)

## Reproduction

Build the release executable and SDK example from the repository root. The stream microbenchmark needs two controller builds. The calibration fixture needs a worker interpreter with PyTorch and CUDA bindings that preserves the fixture's module path.

```sh
cargo build --offline --locked --release -p muxrt --bin muxrt --example stream_input
python3 -m unittest tests.plugins.stage_entrypoints tests.runtime.worker_memory_provider
python3 -m tests.runtime.stream_input_turn
python3 -m tests.scheduler.step_budget
taskset -c 12-15 python3 -m replays.benchmarks.scheduler_ticks.stream_inputs \
  "$CONTROL" target/release/muxrt samples.json --contested --repeats 120
python3 -m replays.runtime.installed_stage_profile "$PROFILE_PYTHON" \
  target/release/muxrt profile.json --site-memory
python3 -m replays.runtime.fixed_delayed_reply target/release/muxrt "$PROFILE_PYTHON" replacement.json
```

The hardware replays reuse the frozen fixtures and deployment settings from the [preceding qualification](../../owner-routing/deadline-budgets/README.md). The multimodal run uses the [Omni package and replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/omni/README.md).
