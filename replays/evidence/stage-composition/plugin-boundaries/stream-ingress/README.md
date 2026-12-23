# Package binding, streamed ingress and fixed readiness

A fallback package can expose a complete runner on one target and request device-specific binding on another. In the fallback bridge, importing every candidate device entry before target selection allowed one unavailable provider to abort the entire load. The regression uses a working opaque target, a failing device binding and a third target with an unsatisfied feature. Only the failing target imports its entry. The working target returns the supplied nested payload through the Rust SDK and service. [Placement regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/local_stage_placement.py)

The Python worker now asks its activation to compose each fixed-readiness reply. A physical backing receipt may be reused by the device. A verified boundary belongs to the specific readiness check. A regression reuses a device receipt across two loads and confirms that only the first reply contains the first runner's verification. [Activation regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py)

## Stream input

The socket validates the sequence and end flag and moves the parsed data into the event. The control executable is from the previous encoder-handoff qualification. Both arms use a checksum worker, the same client in each comparison, and the same socket protocol. Every payload has eight warmups and 40 timed appends per start on CPU cores 0–7. Each client runs two starts per arm. Timings include the complete request and reply. [Replay harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/stream_inputs.py)

| Input | Python control / current median, ms | Rust control / current median, ms |
| --- | ---: | ---: |
| 16 integers | 0.034 / 0.034 | 0.030 / 0.030 |
| 8,192 integers | 1.608 / 0.766 | 0.922 / 0.616 |
| 65,536 integers | 7.726 / 5.281 | 5.953 / 4.166 |
| 64,000 PCM bytes in base64 | 0.824 / 0.707 | 1.070 / 0.679 |

The Rust trial uses the same Rust client executable for both controllers in reversed treatment order. Each arm verified checksums and ordered input acknowledgements. The structural saving applies to arrays and objects. The base64 result includes host timing variability. [Latency summary](stream-summary.json) · [Python raw](stream.json.gz) · [Rust raw](stream-rust.json.gz)

## Fixed devices and four-model service

The Intel NPU classifier returned digit 3 through the SDK and service under a 113 MiB host grant. A second run used a package-defined denoising stage bound to three physical NPU graphs. The ready instance confirmed 367,476 backed bytes inside a 145 MiB host grant. An ordinary request matched the reference latent within 0.002. A session with two guidance appends gave identical SDK and service output. The checks used the device node in a temporary container. [Native NPU](npu-classifier.json) · [Package NPU](npu-denoiser.json) · [Denoiser package builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/dual_denoiser.py)

Each four-model start used the frozen coincident-arrival schedule, six arrivals per role, a 42 ms turn budget and a 120 ms audio target. The package selection and fixed grants match the preceding encoder-handoff qualification. Starts A and B used the ingress change. Final 1 and Final 2 also used the activation-scoped readiness change. All audio partials, final tokens, generated tokens, embedding values and decisions matched the control, and all audio responses met their deadline. [Prior qualification](../encoder-handoff-grants/README.md) · [Matched history and tail attribution](four-model-history.json) · [Raw service replays](mixed.json.gz)

| Start | Generation active tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Best per metric across 146 prior starts | 365.87 | 29.23 | 364.82 | 6.26 | 5.61 |
| A | 366.54 | 34.15 | 368.26 | 10.22 | 8.98 |
| B | 361.82 | 34.03 | 369.05 | 13.00 | 9.51 |
| Final 1 | 362.06 | 34.62 | 370.66 | 14.41 | 14.08 |
| Final 2 | 360.34 | 36.14 | 368.86 | 11.92 | 4.58 |

Each start has six observations per role, so nearest-rank P95 is the slowest arrival. The slowest Final 1 decision spent 8.85 ms queued before first dispatch and 0.86 ms from dispatch to service completion. Its client completion was 14.08 ms after scheduled arrival. Of that queue wait, 5.98 ms overlapped the audio encoder input turn and 2.65 ms overlapped the embedding turn. The entire audio turn took 7.46 ms at the service and 5.01 ms inside the worker. The worker interval includes host work and device execution. Client and service measure different intervals. The four starts do not establish a repeatable overall throughput or latency gain.

## Frozen generation runs

All 388 requests reproduced the exact token sequence on the final build. Each row uses the original package, device, request policy and activation receipt for that panel. Rates are tokens per second. Deltas compare to the highest previously recorded value for each metric at the time of this run. [Six-panel report](language-report.json) · [Trace and activation receipts](language)

| Panel | Requests | Decode | End-to-end | Decode vs best | End-to-end vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 366.85 | 351.46 | -0.083% | -0.155% |
| 08b-short | 48 | 372.76 | 336.46 | -0.142% | -0.197% |
| 4b-long | 64 | 124.70 | 119.56 | -0.020% | -0.043% |
| 4b-short | 42 | 250.08 | 219.25 | -0.032% | -0.093% |
| 8b-long | 64 | 112.24 | 105.38 | -0.027% | -0.039% |
| 8b-short | 42 | 215.10 | 186.41 | -1.029% | -0.905% |

The strict historical-high gate failed on these six runs. The final controller SHA-256 is `3fb840405fc91ba1a9494ea794d2f5a6bcac2c3700bedfab72b1db375625a1e6`. Rust workspace tests passed (182), as did the scheduler-free SDK suite (20).

The largest shortfall was on 8B short. A further standalone start returned the same 42 sequences at 215.16 decode and 186.52 end-to-end tok/s (-1.004% and -0.847% versus prior highs). The six-panel table retains its original run. [Standalone repeat](repeat)
