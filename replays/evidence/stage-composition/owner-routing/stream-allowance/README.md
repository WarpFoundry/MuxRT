# Time available to a worker while a peer awaits a stream response

The scheduler grants a single worker a time allowance at a committed execution boundary. A waiting stream can have an arrival target even when the number of steps to its next response is unknown. In that case the existing policy permits no optional delay on an eligible competing route. A single turn or weight renewal now stops estimating as soon as that minimum reaches zero. When several peers have positive margins, the same serial queue costs still apply. Batch construction retains individual peer identities because some peers can join the batch. Model packages keep their own yield points. [Scheduler implementation](../../../../../src/platform/crates/dispatch/src/queue/deadlines.rs) · [Batch selection](../../../../../src/platform/crates/dispatch/src/queue/batching.rs)

## Host scheduling cost

A CPU-only benchmark pinned to CPU 14 compared the previous and updated dispatchers with identical request order, device costs and compiler settings. Each sample follows 100 warmups and times 5,000 calls. Values below are medians over three independent process starts per binary. Both returned zero allowance for the waiting stream on every timed call. The position is the stream's place relative to the untimed backlog in the dispatcher's lookup order. Higher-priority dispatch order is a separate decision. [Benchmark](../../../../benchmarks/scheduler_ticks/deadline_routes.rs) · [Trials with both positions](position-trials.json)

| Other queued requests | Stream first, previous / updated ns | Stream last, previous / updated ns |
| ---: | ---: | ---: |
| 0 | 176.6 / 102.9 | 177.7 / 104.3 |
| 64 | 522.6 / 107.4 | 511.4 / 445.0 |
| 512 | 3127.3 / 112.6 | 3153.3 / 3098.9 |

When the zero-margin peer comes last the scheduler still visits the preceding entries. The host measurement excludes GPU execution and socket delivery.

## Four co-resident models on one RTX 5060 Ti

Two independent starts per cell served six coincident arrivals per role. All cells reproduced the frozen audio, decision, embedding and generation controls and passed cancellation, fixed-grant and 120 ms audio checks. All workers used CPUs 0–7. The engine comparison retained each model's release and stage bindings. A separate experimental speech release changed just `targets.cuda.worker_options.decoder_turn_steps` from 4 to 24 in the Whisper-Interactive-Encoder-0-2 manifest. Its original files, resource grants and stage exports were shared. The cap applies to the package's decoder loop, which consults the advisory time budget and yield flag between tokens. A CUDA turn can also finish sooner on EOS or a phase change.

| Controller and speech token cap | Speech P95 ms | Decision P95 ms | Embedding P95 ms | Generation P95 ms | Active generation tok/s | Final speech dispatches by start |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous, 4 | 33.78 | 11.09 | 11.45 | 370.18 | 362.84 | 7 / 7 |
| Previous, 24 | 36.58 | 13.52 | 13.24 | 370.58 | 363.54 | 2 / 2 |
| Updated, 4 | 37.89 | 11.86 | 13.41 | 374.56 | 360.78 | 7 / 8 |
| Updated, 24 | 31.18 | 11.04 | 8.45 | 372.31 | 363.35 | 2 / 2 |

Each P95 uses all 12 arrivals for that role across its two starts. On the updated controller with the default speech release, the last audio chunk waited 5.80 and 0.07 ms for its first dispatch. The summed worker intervals were 22.77 and 25.61 ms. Worker timing includes model code and device work. Only the first updated default start was used for the historical gate. It met 0 of five individual records across 190 matched starts. [Mixed trials](mixed.json.gz) · [End-to-end and queue intervals](arrival-costs.json) · [Historical gate](mixed-history.json)

## Independent speech and decision checks

The 24-token cap reduced the solo speech corpus median from 21.95 to 20.79 ms and changed its P95 from 37.67 to 37.34 ms. Both releases ran all 73 utterances twice and matched output digests. In a separate replay, decisions arrived 12–40 ms after speech acceptance. Across 64 arrivals per release, decision end-to-end P95 was 2.46 / 2.76 ms with caps 4 / 24. Speech service P95 was 28.76 / 25.36 ms. The four-model default retains its original cap. [Corpus results](corpus-summary.json) · [Individual utterances](corpus.json.gz) · [Arrival replay](offsets.json.gz)

## Release checks

The six isolated language panels pinned the preceding activation, request policy, device grant, worker affinity and frozen tokens. All 388 outputs matched and 0 of twelve throughput metrics reached their preceding highs. Rates below show actual / preceding high in tok/s.

| Panel | Requests | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 366.969 / 367.154 | 351.600 / 352.005 |
| 08b-short | 48 | 372.668 / 373.291 | 336.274 / 337.126 |
| 4b-long | 64 | 124.664 / 124.725 | 119.573 / 119.622 |
| 4b-short | 42 | 249.752 / 250.172 | 218.939 / 219.456 |
| 8b-long | 64 | 112.448 / 112.465 | 105.565 / 105.594 |
| 8b-short | 42 | 218.207 / 218.279 | 188.765 / 188.791 |

The offline Rust SDK ran ordinary and speculative 8B inference. An incompatible provider failed before socket publication. Interleaved Omni sessions matched image, audio and combined outputs. A physical Intel NPU ran a denoiser through the SDK and service, and a second start lacking 45 MiB was denied while its peer continued. A retired CUDA worker's delayed result could not advance a replacement serving the same request ID. The workspace passed 185 Rust tests and the standalone SDK configuration passed 20. [Language results](language-report.json) · [Startup and request receipts](language/) · [SDK](sdk.json) · [Omni](omni.json.gz) · [NPU](npu.json) · [NPU capacity](npu-denial.json) · [CUDA replacement](replacement.json)
