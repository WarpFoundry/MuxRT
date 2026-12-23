# Release selection by instance memory protocol

A fixed CUDA deployment can reject a release whose selected graph provider requires a different allocator. The package declares the protocol for each provider, deployment determines the protocol of the selected physical queue, and the worker confirms its actual grant. The check runs before model construction. Unmanaged mode leaves the allocator choice to the worker, so the full-layer graph also retains its activation check for the native PyTorch allocator.

## Hardware results

On one RTX 5060 Ti, a loopback release index offered two versions of the same Qwen3.5-0.8B model. Both exposed the same prefill contract. The full-layer graph had a synthetic selection estimate of 1 ms and supported unmanaged memory. The feed-forward graph had a 5 ms estimate and supported the fixed async CUDA pool. Pinning the full-layer release failed at resolution and named the slot. An unpinned deployment chose the feed-forward release through the service and offline SDK. The service reserved 5,258 MiB on the GPU. Both clients reproduced the same 12 frozen output tokens from a 93-token prompt. The estimates exercised ranking, and the throughput measurements appear below. [GPU selection and tokens](gpu.json)

The Intel NPU ran three denoising steps on its built-in queue and via an external device plugin using a different queue namespace. Both selected the same denoising stage, produced the same latent, confirmed a 145 MiB host-domain grant and advanced the hardware busy counter. The offline SDK reproduced the external worker's output. [NPU receipts](npu.json)

A single GPU also served generation, incremental speech recognition, embedding and decision requests with six coincident arrivals per role. All returned the expected outputs. Fixed grants survived cancellation. The 120 ms speech deadline held for every chunk. The speech, generation, embedding and decision P95 times were 38.05, 372.53, 12.61 and 12.87 ms. Generation delivered 360.58 tokens/s of active time. None of these five values matched its best archived observation across 109 comparable starts. At the slowest embedding arrival, 6.59 ms of its 6.62 ms initial queue wait overlapped generation prefill. [Timed trace](mixed.json.gz) · [Historical comparison](mixed-history.json)

## Hot path and language replay

The final executable ran an identical three-step worker twice with a release-bound step and twice with its built-in step. In ABBA order, with 1,024 catalog plans, CPU affinity 0–7 and 200 warm requests per start, built-in request medians were 64.34 and 66.12 µs. Bound request medians were 70.07 and 63.81 µs. Median inter-step intervals were 13.43 and 13.83 µs built in, and 14.76 and 13.52 µs bound. Binding happens during LOAD and both routes execute the same Python function. These samples do not establish a throughput advantage for either route. [CPU samples](tick-samples.json.gz) · [Identical-step fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/fixture.py)

The stage-placement build replayed all six frozen generation panels. All 388 requests reproduced the reference tokens. The long 4B and 8B panels reached both prior throughput records. The other eight measurements were between 0.03% and 0.22% below their respective highs. These are observed maxima across repeated runs. One run cannot attribute sub-percent variation to a particular code change. [Exact sequence and rate comparisons](language-report.json) · [Activation receipts and traces](language)

| Model | Panel | Requests | Decode tokens/s | End-to-end tokens/s |
| --- | --- | ---: | ---: | ---: |
| 0.8B | Short | 48 | 372.53 | 336.22 |
| 0.8B | Long | 128 | 366.56 | 351.25 |
| 4B | Short | 42 | 249.98 | 219.25 |
| 4B | Long | 64 | 124.72 | 119.61 |
| 8B | Short | 42 | 217.26 | 188.01 |
| 8B | Long | 64 | 112.27 | 105.42 |

The language and four-model performance results use controller digest `6e4a948d`. A preliminary build reproduced the same 388 requests and reached one of twelve preceding records. Its samples are included in the history for the stage-placement build. The subsequent missing-launcher error fix uses digest `3884eb41`. This executable ran the GPU selection, NPU inference and warm CPU comparisons. The full language timing suite was measured before that error-path fix. [Preliminary rates](screen-report.json) · [Preliminary traces](screen)

## Reproduction

Use the original interactive prefill package with two separate copies of its manifest and implementation files. Apply the [guarded full-layer patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/guarded-release.diff.gz) to one copy and the [feed-forward patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/pinned-routing/suffix-release.diff.gz) to the other. Set the prefill provider's `memory_backings` in the first manifest to `["unmanaged"]` and in the second to `["cuda-async-pool"]`. Set the CUDA target's `step_ms` to 1 and 5 respectively. Use the optional MTP worker installed for this release. Run from the repository root with the package's normal Python dependencies available.

```sh
cargo build --release -p muxrt --bin muxrt --example stream_input --locked
python3 -m replays.benchmarks.stage_composition.backing_releases \
  "$guarded" "$suffix" "$worker" target/release/muxrt target/release/examples/stream_input \
  replays/evidence/speculative-decode/qwen35-08b/short/resident_width3.jsonl.gz gpu.json
python3 -m replays.plugins.npu_queue_class "$npu_package" target/release/muxrt npu.json \
  --sdk target/release/examples/stream_input
python3 -m tests.plugins.local_stage_placement
python3 -m replays.integration.release_index
```

Local discovery exercised alternate profiles, an explicitly fixed target in a legacy elastic catalog, custom queue names and an unselected provider. The indexed regression exercised refusal before invoking the optional Python binder on a native-only host. Static SDK and service plans exercised the same rejection before worker launch. A profiled service additionally checked that an incompatible plan did not execute its identity probe. The Rust workspace passed 176 tests and the scheduler-free build passed 20.
