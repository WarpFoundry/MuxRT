# Plugin declarations and resident release ownership

The controller comparison uses the parent of `3e88fb4` and the controller built from that commit. The final worker uses the shared plugin contract introduced in `d7825ab`. [Binary hashes and test counts](builds.json)

## Plugin activation

A directly supplied plan with an unrecognized adapter source previously imported the model and accepted the load. The same input now returns the catalog planner's configuration error before importing the model. Valid installed adapters and release-local adapters retain their loading behavior. [Before and after](adapter-source.json) · [Public worker and catalog test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/task_runner.py)

## Cold and resident releases

Two registered queues share one memory domain in this service replay. A device provider first reports a queue offline, then reports recovery. Its low-cost plan has missing weights. Automatic admission chooses the other plan with available weights. After the worker reads its weights into memory, detaching its release directory preserves the PID and output. An explicit status query observes the on-disk change. Stopping the worker and submitting again installs the weights and returns the same output from a new PID. [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/recovered_release.py)

The timing case uses a synthetic CPU worker, one weight file and 255 additional unique shards. Each controller ran twice in previous/current/current/previous order, with 120 batch-one Unix socket requests per store condition per start. Timings include the round trip. The detached-directory case retains all verified objects on disk. [Samples](store-samples.json.gz) · [Summary](store-summary.json)

| Store state | Previous median | Current median | Previous P95 | Current P95 |
| --- | ---: | ---: | ---: | ---: |
| Installed directory present | 42.66 µs | 39.79 µs | 160.15 µs | 67.80 µs |
| Installed directory detached | 170.31 µs | 36.30 µs | 268.44 µs | 200.01 µs |

## Device and model replays

Four coincident tasks on the same GPU used frozen arrivals, fixed reservations, the same plugin implementations and the same isolated reference outputs. Controllers ran in current/previous/previous/current order. The pooled P95 covers 12 requests per role and equals their maximum. Each arm recorded zero ASR misses against 120 ms. Embeddings, transcripts, decisions and generation tokens matched. [Service traces](mixed.json.gz) · [Per-start and pooled results](mixed-summary.json) · [Historical comparison for the first current start](mixed-history.json)

| Metric | Previous controller | Current controller |
| --- | ---: | ---: |
| Speech P95 | 37.76 ms | 40.53 ms |
| Generation P95 | 370.20 ms | 371.08 ms |
| Embedding P95 | 13.31 ms | 10.03 ms |
| Decision P95 | 13.50 ms | 8.06 ms |
| Generation tokens per active second | 362.80 | 362.57 |

Diffusion and Whisper reproduced the archived latents and transcript with and without stage declarations. Denoising progressed during each speech stream. The BF16 Omni Thinker matched its image, audio and joint reference outputs and held the same grant during overlapping requests. The initial Omni run selected the language worker environment and failed image processor loading. The recorded run uses the multimodal worker environment from the archived test. [Diffusion and speech](diffusion.json.gz) · [Omni](omni.json)

The pruned INT8 4B package reproduced six chat outputs and its top-128 distribution. The Intel NPU executed its graph after a batch-width grant was returned and reissued. Timed-out GPU work had a closed pipe before a replacement reused the request ID, and stopping the replacement released its grant. [Pruned 4B](pruned.json) · [NPU grants](npu.json) · [GPU worker replacement](replacement.json)


## Frozen generation panels

All 388 requests matched their frozen token sequences. The service ran each panel with its original model, device, bindings, grants and generation settings. Each throughput comparison uses the highest matched observation from earlier archives. This run reached 0 of 12 historical highs. The largest shortfall was 1.075%. The panel replay records complete token arrays and activation receipts alongside the [historical comparison](language.json).

| Panel | Requests | Decode tok/s | Whole-request tok/s | Decode vs best | Whole request vs best |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-short | 48 | 373.04 | 337.00 | -0.084% | -0.043% |
| 08b-long | 128 | 366.93 | 351.46 | -0.062% | -0.154% |
| 4b-short | 42 | 249.20 | 217.10 | -0.388% | -1.075% |
| 4b-long | 64 | 124.64 | 119.55 | -0.070% | -0.062% |
| 8b-short | 42 | 218.32 | 188.88 | -0.045% | -0.053% |
| 8b-long | 64 | 112.47 | 105.60 | -0.015% | -0.017% |

The largest shortfall in the full run was the 4B short whole-request rate. A separate previous/current/current/previous replay of that panel held the worker, model package and request sequences fixed. All 168 outputs matched. Across the two starts per controller, the whole-request rate changed from 218.79 to 219.23 tok/s (+0.202%). Decode changed from 249.46 to 250.02 tok/s (+0.225%). The six-panel table retains the original measured run. [Paired controller replay](4b-short-repeats/summary.json)
