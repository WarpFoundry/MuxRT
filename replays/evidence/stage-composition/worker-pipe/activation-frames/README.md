# Worker activation and result framing

A Python package can expose one fused forward, a cooperative runner, or compatible providers for selected stages. Each accepted LOAD publishes one runner with its checkpoint codec, warmups, device receipt and resource callbacks. The worker constructs the candidate and encodes its receipt before replacing its active handles. Fixed physical backing belongs to the process, and the scheduler owns the corresponding grant. Session steps and operator calls continue to use the bound objects.

## Plugin and hardware checks

| Qualification | Observed result |
| --- | --- |
| Replacement LOAD | Three cases failed on the preceding driver. A broken hook, a failing pool read and an invalid load receipt now each leave the previous runner and warmup usable. A subsequent valid replacement succeeds. [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py) |
| Invalid model text | A batch member emitting an unpaired surrogate released only its own session. The public service returned a request error, accepted the same ID again, and returned valid Unicode text from the same PID. [Batch regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/worker_text_results.py) · [Service receipt](utf8-service.json) |
| Independent release | A minimal installation with the built-in model descriptors removed ran external packages through CLI, SDK and service. Tests included a one-call model, pruned packed weights, graph steps, batching and stale-weight rejection. [Minimal install](minimal-install.json) |
| CUDA multimodal | Audio, vision and text bound independently within the Qwen2.5-Omni-3B Thinker worker. Image, audio and combined inputs matched reference generation. Two interleaved sessions reproduced the isolated results. Twelve alternating timing pairs are recorded. [Omni replay](omni.json.gz) |
| Intel NPU | The built-in and externally named queues activated the same three compiled denoising steps, returned the same latent and reported a 145 MiB host-domain grant. The offline SDK also exercised the external deployment. [Device and SDK receipts](npu.json) |

The Rust workspace passed 180 tests. The scheduler-free build passed 20. Python activation, UTF-8 handling, runner and stage binding tests were included in a 22-test run.

## Frozen output replay

The CPU fixture returns the four previously recorded model outputs through the public service. The codec measurements time encoding the complete ABI reply. The service measurements include the client, scheduler, IPC and output conversion. Model computation is excluded. Both worker snapshots used the same release controller, cores 0–7 and identical input data. Each start checked 400 responses per output after warmup. The control/candidate/candidate/control order was repeated twice. The first sequence released the benchmark lock between starts. The second kept it throughout. [Per-start medians and p95](cpu-summary.json) · [Individual samples, source hashes and affinity](cpu-replays.json.gz)

The 1,536-float embedding frame shrank from 33,917 to 32,372 bytes. Across four starts per driver, median encoding time overlapped at 315–318 µs for the control and 310–320 µs for the candidate. Median public service latency ranged from 766–851 µs for the control and 636–929 µs for the candidate. Small decision frames encoded in about 0.8 µs with the candidate versus 1.2 µs with the control. This experiment isolates reply costs and does not establish an end-to-end embedding speedup.

## Frozen GPU performance gates

All 388 generated sequences on the six frozen 0.8B, 4B and 8B short and long panels matched token for token. The candidate finished 0.037–0.687% below the corresponding previous best on the twelve decode and end-to-end throughput metrics. The biggest difference occurred on 4B short. [Per-panel comparisons and historical sources](language-report.json) · [Activation receipts and request traces](language)

| Same-GPU workload | ASR p95 ms | Generation p95 ms | Embedding p95 ms | Decision p95 ms | Generation tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 34.02 | 368.42 | 11.34 | 8.02 | 363.24 |
| Candidate start 1 | 35.15 | 369.19 | 14.26 | 11.68 | 363.62 |
| Candidate start 2 | 36.05 | 371.18 | 16.46 | 12.65 | 360.89 |

The four-task replay preserved the isolated results, cancellation behavior and fixed grants. Both candidate starts met the 120 ms ASR p95 target. Neither reached any of the five best values from the 131 preceding matched starts. Embedding and decision p95 were higher in both candidate starts than in this control. The candidate's longest recorded embedding queue wait was 9.8 ms. Encoding measurements alone do not explain the mixed-workload latency. [Comparisons and historical sources](mixed-summary.json) · [All three service replays](mixed.json.gz)

## Reproduction

Run from the repository root with the release controller and SDK built. Use an untouched source snapshot for the control. The frozen payloads are read from the existing regression archive.

```sh
python3 -m unittest tests.runtime.activation_reload tests.runtime.worker_text_results tests.runtime.worker_step_timing
taskset -c 0-7 python3 -m replays.benchmarks.scheduler_ticks.worker_frames \
  "$CONTROL_SRC/runtime" target/release/muxrt control.json --repeats 400
taskset -c 0-7 python3 -m replays.benchmarks.scheduler_ticks.worker_frames \
  src/runtime target/release/muxrt candidate.json --repeats 400
```

The [encoder qualification](../../plugin-boundaries/encoder-shapes/README.md) describes the frozen language panels and four-model workload. The same inputs, budgets and affinity apply here. The [Omni and diffusion commands](../../plugin-boundaries/release-entrypoints/README.md) identify their local model and interpreter inputs.
