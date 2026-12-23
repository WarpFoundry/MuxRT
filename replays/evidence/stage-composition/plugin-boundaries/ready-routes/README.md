# Ready routes and model-owned handoffs

The controller executable for this qualification is `be7aec4b` (source through `ebdb817`). The comparison executable is `3884eb41` (source through `6fb1ca9`). SHA-256 digests appear in the individual traces. The subsequent Python resolver change at `1a31fac` copies metadata only when resolving a device-specific package binding. It was checked separately through a two-queue catalog test and real NPU activation.

## Access, resolution and activation

| Boundary | Check | Result |
| --- | --- | --- |
| Unix socket | Three identical worker turns, 200 warm waves per start, CPU affinity 0–7, two runs per executable in ABBA order | With four simultaneous clients, median time to acceptance was 82.53–84.02 µs on the comparison executable and 72.79–73.80 µs on the current one. Median completion was 247.49–251.09 µs and 225.80–226.12 µs respectively. Completion medians at width one and sixteen varied in both directions. [Samples](socket-bursts.json.gz) |
| Release preparation | Two workers, one delayed HTTP artifact, followed by a digest mismatch on a separate start | While bytes were in transit the busy worker continued. Successful preparation triggered a handoff and the foreground returned 42 before the background resumed. A failed digest produced an artifact failure for the foreground alone. [Receipts](release-preparation.json) |
| Device binder | One plugin consumes nested metadata when preparing two independent queues | Both resulting plans retain the verified file digest, physical domain and original reservation. [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/local_stage_placement.py) |
| Fixed placement | One GPU embedding worker and two Intel NPU classifiers | 36 mixed requests completed. Each classifier held a 113 MiB shared-memory grant. A second launch one MiB below the combined peak failed while the first worker continued. The service and standalone SDK also enforce admission when launching independently. [Hardware run](cross-device.json) |
| Stage activation | A three-step denoiser on a physical Intel NPU, through the built-in and external device provider | Both produced the same latent and acknowledged the 145 MiB host-domain grant. The external route also ran through the offline SDK. [Hardware and SDK receipts](npu-denoiser.json) |

## Model-owned prefill experiment

A release can yield after the first recurrent attention operation and retain a private residual for each session. An uninterrupted call runs the feed-forward graph immediately. A resumed call uses the saved residual without repeating attention. Only the experimental release selects this provider. The comparison used the same recurrent verifier and fixed CUDA async pool.

The cooperative prefill test interleaved four inputs including two different prompts of identical shape, early stop and a one-token fallback. All 50 tensors per case and generated tokens matched whole prefill. Dropping a paused session released its partial hidden state. [State and output comparisons](attention-states.json)

With the yield hint already set, the 93-token prompt reached its new boundary in 928–932 µs, compared with 1,033–1,040 µs for the full first layer. The reverse prompt took 931–936 µs and 1,041–1,044 µs respectively. Medians are from two starts per configuration, 80 observations each, using the async allocator. The unmatched 92-token input completed the first layer in both providers. [Samples and boundary names](first-turn.json.gz)

The frozen four-model workload has six coincident arrivals per role on the same GPU. Both starts with the ordinary stage and both with the experimental stage reproduced the isolated outputs, honored cancellation and kept fixed grants. The experimental stage returned zero attention handoffs in these two runs, so the controlled time saving cannot be attributed to an end-to-end speedup on this arrival trace.

| Stage and start | Speech P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ordinary A | 36.27 | 372.20 | 11.20 | 11.87 | 360.18 |
| Ordinary B | 31.35 | 367.43 | 7.97 | 8.92 | 363.20 |
| Attention handoff A | 36.41 | 372.31 | 9.60 | 9.93 | 362.28 |
| Attention handoff B | 35.07 | 371.48 | 11.09 | 6.54 | 361.89 |
| Best prior value per metric across 110 matched starts | 29.23 | 364.82 | 6.26 | 5.61 | 365.87 |

On ordinary start B, 5.16 ms of the slowest decision request's initial queue wait overlapped embedding. None of these four starts reached a prior contention record. The 120 ms speech target held on all four. [Trace by request](mixed.json.gz) · [Matching history and record sources](mixed-history.json)

## Frozen language workloads

All 388 requests across the six 0.8B, 4B and 8B panels reproduced the exact reference tokens. The short 4B panel reached the prior best for both decode and request throughput. The ten other rates were 0.01% to 0.35% below their matched records. The comparison includes the preceding screening run on controller `5aa421a6`, which reproduced all 388 requests and reached three of its twelve preceding records. The benchmarks use the original request policy and placement for each panel. [Final comparisons](language-report.json) · [Final traces](language) · [Screening comparisons](screen-report.json) · [Screening traces](screen)

The Rust workspace passed 180 tests and the scheduler-free build passed 20. The Python stage entrypoint and task-runner suites passed 12 tests. The release-index integration and two-queue catalog regression also passed.

## Reproduction

Use the fixed-pool feed-forward release described in the [memory backing qualification](../memory-backings/README.md#reproduction). Apply the [attention-provider delta](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/ready-routes/attention-provider.diff.gz) to a separate copy of its manifest and implementation files. Use the release's normal MTP interpreter and set `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` for the direct GPU tests. The first-turn benchmark defaults to 80 observations per prompt.

```sh
python3 -m tests.plugins.local_stage_placement
python3 -m replays.integration.release_yield target/release/muxrt preparation.json
python3 -m replays.benchmarks.scheduler_ticks.socket_bursts target/release/muxrt burst.json --width 4
"$worker" -m replays.benchmarks.stage_composition.composed_prefill_states "$split" "$reference" states.json --attention-handoff
"$worker" -m replays.benchmarks.stage_composition.prefill_first_turn "$split" "$reference" turns.json --attention-handoff
```
