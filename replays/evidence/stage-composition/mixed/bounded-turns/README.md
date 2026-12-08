# Qualification of package-owned Whisper turns

Two fixed-grant Whisper packages run the same encoder graph, greedy decoder and weights. The changed package binds a decoder turn provider with a maximum of four steps. The worker checks the remaining time and its instance yield hint between token steps. The service grants a 42 ms maximum. Measured one-shot inputs include silence, the original 11-second recording, a one-second clip, a different language prefix, a one-token limit, 30 seconds of repeated audio and a repeated original request. Both workers returned identical text, token IDs and finish reasons in all seven cases. Each worker held 936 MiB of CUDA quota and 1040 MiB of host quota. The historical clip retained its 23 reference tokens.

| Same-device load | Single-step package | Four-step package |
| --- | ---: | ---: |
| Four coincident arrivals, audio P95 | 100.36 ms | 76.07 ms |
| Same replay, generation P95 | 493.24 ms | 478.97 ms |
| Same replay, embedding P95 | 34.81 ms | 28.74 ms |
| Same replay, decision P95 | 31.46 ms | 29.82 ms |
| Same replay, active generation throughput | 282.50 tok/s | 285.12 tok/s |
| Generation starts 80 ms before audio, final audio response | 75.35 / 73.27 ms | 53.72 / 57.79 ms |
| Same paced replay, active generation throughput | 281.10 tok/s | 284.19 tok/s |
| Concurrent DDIM, final audio response | 59.97 / 60.58 ms | 48.42 / 48.00 ms |

The four-model comparison used two independent starts per controller/package combination. The engine executable stayed fixed at 6ab058f. There were 12 requests per role in each arm and P95 is the maximum at that sample size. Each of the 48 audio chunks across the paced and coincident starts met the 120 ms target. In the coincident runs the final chunk needed 25 dispatcher turns with the control and seven with the bounded provider, including encoding and terminal delivery. The bounded provider returned 4, 4, 4, 4, 4 and 3 tokens. Peer results, partial transcripts and retained grants passed the reference checks. The historical coincident panel reached 19.16 ms embedding P95 and 19.47 ms decision P95. Both were below the new P95 values.

The additional device-sharing replay used 48 diffusion requests, each taking three model-defined steps. All 144 steps completed with the exact same latents and a matching transcript per start. The two packages' staged runs are compared in the table. The raw file also contains the whole-package checks and seven paired audio outputs. These tests use one source recording with controlled variations and do not establish corpus-wide accuracy.

To stage the variant, run `python3 -m replays.benchmarks.stage_composition.whisper_package SOURCE DESTINATION --encoder waveform-graph --decoder-turn-steps 4`. Omit the last option for the control. Run `replays.benchmarks.stage_composition.whisper_turns CONTROL VARIANT WAV SERVICE WORKER_PYTHON OUTPUT` as a Python module. For contention, use the [mixed replay](../README.md#coincident-arrivals) or `replays.benchmarks.stage_composition.diffusion_audio WORKER_PYTHON SERVICE PACKAGE WAV OUTPUT --step-slice-ms 42`. [Per-start and pooled results](summary.json) · [Raw service receipts and trials](trials.json.gz)

A separate four-start crossover attributed each short request's first wait to other worker dispatches on the same device. The approximate wait interval ends at its first dispatch and spans the queue time recorded by MuxRT. In the bounded arm, five of 12 embedding requests and five of 12 decision requests waited at least 20 ms. Every one overlapped generation prefill for 25.07–28.40 ms. The longest decision wait was 30.01 ms, including 26.98 ms of prefill and 2.92 ms of embedding. In the single-step arm three of 12 requests per short task exceeded 20 ms and all overlapped generation prefill. These durations include the worker command and its response. They are distinct from individual CUDA kernel durations. [Attributed waits](peer-waits.json) · [Complete diagnostic traces](peer-waits.json.gz)
