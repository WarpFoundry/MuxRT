# Stream deadlines on independent compute queues

Two Whisper workers shared one CUDA compute queue. Each held a fixed 936 MiB CUDA grant and a 1040 MiB host grant. A CPU worker held one request in flight, with a second hard-deadline request acknowledged and queued behind it. Two audio streams supplied the same 176,000 PCM samples while a gate held the GPU queue. The background append arrived first. The other append requested a 1 ms response target. Both streams returned the same 23-token transcription. The experiment measures dispatch order and queue handoff. The transcription itself takes longer than the requested target.

| Start order | Controller | First GPU stream | GPU gate release to target stream dispatch |
| --- | --- | --- | ---: |
| Control then candidate | Control | Background | 9.277 ms |
| Control then candidate | Candidate | Targeted audio | 0.031 ms |
| Candidate then control | Candidate | Targeted audio | 0.053 ms |
| Candidate then control | Control | Background | 9.535 ms |

The order changed in both crossover pairs. The base controller already handled an independent deadline in flight. A second hard deadline waiting on that CPU queue exposed the regression. A dispatcher regression also checks that an urgent hard deadline sharing the stream's compute queue retains precedence. Run the [service replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/stream_dispatch_order.py) with `--queued-deadline`, then repeat with `--current-first`. [Service-clock traces and receipts](speech-order.json.gz) · [Controller identities and test counts](builds.json)

## Four simultaneous requests on one GPU

Whisper, Qwen3.5-0.8B, embedding and decision requests used the frozen six arrival times, fixed grants, isolated output references and CPU affinity. The control and scheduling change ran in ABBA order. Two additional starts used the same candidate controller and the updated Python worker. Each row pools 12 observations per task. Its nearest-rank P95 equals the maximum. All runs preserved the releases, selected providers, fixed reservations and cancellation behavior. Embedding vectors matched the reference exactly. [Raw starts](mixed.json.gz) · [Per-start and pooled measurements](mixed-summary.json)

| Build | Speech P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Generation active tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 38.63 | 372.51 | 12.96 | 11.71 | 362.68 |
| Scheduling change | 35.35 | 370.43 | 13.48 | 13.30 | 361.94 |
| Scheduling and worker changes | 39.77 | 372.48 | 13.71 | 13.33 | 361.25 |

Every speech request met the 120 ms response target. Neither final start reached any of the five individual records from the 300 matched historical starts. The shared-GPU replay exercises a different contention pattern from the independent CPU deadline experiment. The small sample limits conclusions about the latency differences.

## Instance-level qualification

The Python protocol tests exercise checkpoint and workspace estimates, replacement activations, frozen plugin entrypoints and memory receipts on single and batched results with null model telemetry. The workspace passed 194 Rust tests, the SDK-only configuration passed 22 and the selected Python suites passed 24. [Activation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/activation.py) · [Protocol regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/session_workspace_protocol.py)

Across four fresh CUDA starts, a three-step DDIM package completed 48 denoising jobs per start alongside Whisper. The stage-selected and whole-package paths matched the archived latents and transcript. Between 27 and 54 denoising turns ran during each audio stream. A physical Intel NPU granted the wider graph once for 12 dispatches, returned its 1 MiB grant and granted it once more for 11 dispatches. A failed wide graph left the 2 MiB base instance usable. [Diffusion and speech](diffusion.json.gz) · [NPU graph receipts](npu.json)

The four-stage BF16 Omni Thinker reproduced the archived image, audio and joint responses. The concurrent image and audio sessions overlapped for 437 ms and returned their respective isolated outputs. The pruned INT8 Qwen3.5-4B package reproduced six chat responses and the top-128 next-token distribution. Its median across five warm chat requests was 318.53 ms. The preceding same-package replay measured 318.22 ms. [Omni outputs and bindings](omni.json) · [Pruned release](pruned.json)

A GPU worker timed out while executing a fixed-grant request. Its old pipe closed. A replacement process accepted the same request ID, returned the expected output, and released its own 416 MiB CUDA grant on stop. [Retirement and replacement receipts](replacement.json)

## Frozen generation workloads

The 0.8B, 4B and 8B Qwen releases used their own workers, fixed grants and selected verification plugins. The 4B long replay used the previously materialized release with revision `3d5d10b3e861ce29d1460d30ae0654e4084c5761c66cc1f0eeb3d02f762de60e`. Its speculative decoder startup probes use 16, 32, 64, 128, 256 and 512 copies of token 17, each with a 17-token output cap. The replay checked each activation against the frozen receipt before serving the measured requests. [Replay driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) · [Historical comparison](language.json)

All 388 requests reproduced their complete frozen token sequences. Each rate was below its matched historical maximum. The largest deficit was 0.128%, for the 8B short whole-request rate. The archive compares one current start for each panel against prior maxima.

| Panel | Requests | Decode tok/s | Whole-request tok/s | Decode vs best | Whole request vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B short | 48 | 373.20 | 336.84 | -0.042% | -0.090% |
| 0.8B long | 128 | 367.10 | 351.78 | -0.014% | -0.064% |
| 4B short | 42 | 250.05 | 219.28 | -0.047% | -0.082% |
| 4B long | 64 | 124.65 | 119.56 | -0.062% | -0.053% |
| 8B short | 42 | 218.26 | 188.74 | -0.074% | -0.128% |
| 8B long | 64 | 112.43 | 105.55 | -0.050% | -0.063% |
