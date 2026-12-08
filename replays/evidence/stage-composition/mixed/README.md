# Four-model single-device contention

A batch-one Qwen3.5-0.8B generator, streaming Whisper, BGE encoder and CUDA decision worker share one RTX 5060 Ti. The original fixed grants, input bytes, 42 ms service slice, 120 ms audio target and timestamped job arrivals are identical. Each replay checks partial transcripts, final tokens, peer responses against its own isolated controls, cancellation and return of transient grants. Each group has two fresh service starts unless otherwise indicated. Compare the per-run observations behind the [summary](summary.json) with the [original replay](../../small-gpu/stream-response/summary.json).

- `historical-engine-old/current` measures the pre-composition executable and the staged service with the eager audio encoder. `pipe-mixed-legacy/staged` compares the eager whole package and its staged equivalent on the newer worker pipe.
- `qualified-wave-off/hint` compares an instance-owned captured waveform frontend and encoder with and without cooperative arrival hints. Both use the same model-specific implementation and fixed grants. `qualified-placement-inherited/pinned` repeats the hint run under inherited placement or with worker CPUs 0–7.
- `wave-hint-all-inherited` pools both inherited-placement hint groups. All 24 audio chunks met the target and final chunk latency ranged from 91.67 to 102.89 ms. Generation delivered 280.70 tokens per active second. Median decision queue time was 1.51 ms. Median embedding completion time was 6.90 ms versus the historical 5.72 ms.
- A further resident/streamed/streamed/resident crossover changes only the BGE release's existing weight stream setting. Removing weight streaming raised median embedding time to 10.16 ms versus 7.45 ms with the original package. The resident variant keeps the same declared quota.

To reproduce the waveform provider, stage the installed ABI 1 package with `python3 -m replays.benchmarks.stage_composition.whisper_package SOURCE DESTINATION --encoder waveform-graph`. Select it as the ASR argument to `replays.benchmarks.decoder_contention.mixed`, use the original clip and production MuxRT binary, and pass `--response-target-ms 120`. Set `MUXRT_COOPERATIVE_YIELD=1` for the hint condition. The five waveform checks compare GPU log-mel features to the checkpoint frontend and include silence and the full 30-second boundary.

## Coincident arrivals

The four-model client can also release generation, embedding and decision requests at the scheduled end of each audio chunk. Add `--coincident-arrivals` to the mixed replay with the 42 ms service slice and 120 ms audio target. Each start warmed all four models, then offered one request of each role at each of six audio boundaries on the same clip. The resident CUDA grants totalled 9,749 MiB. Actual client submission was within 1.88 ms of the common planned release. The run measures concurrent requests under fixed grants; it does not measure peak physical usage.

| Service and releases | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Generation active tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pre-composition service, original packages | 103.90 | 506.49 | 40.06 | 41.02 | 275.14 |
| Current service, original packages | 100.01 | 498.95 | 37.37 | 37.81 | 280.34 |
| Current service, waveform encoder, packed embedding and cooperative hints | 89.54 | 490.73 | 19.16 | 19.47 | 282.51 |

Latency starts at the scheduled release and ends at delivery to the client. Each row pools two independent starts with 12 requests per role. Nearest-rank P95 is the maximum with this sample size. All 36 audio boundaries met the target. Transcripts, generation token IDs and decisions matched across conditions. The largest absolute difference between embedding coordinates was 9.31e-8. The current optimized and pre-composition arms ran in current/old/old/current order. The two current-service whole-package starts followed. The historical binary used the current Python worker support from the checkout. The third row changes both model providers and the yield setting.

Recompute from all six raw traces with `python3 -m replays.benchmarks.decoder_contention.coincident_report replays/evidence/stage-composition/mixed/coincident`. [Per-start measurements and output checks](coincident/summary.json)

## Foreground arrival during 4B verification

The original 4B XPress benchmark starts a 160-token generation and submits one CUDA decision 85 ms later. Both models have fixed grants, with a 42 ms service slice. Every trace confirmed that the decision ran after generation began and before it finished. The original package manifest, prompt IDs and 160-token output digest matched the historical run. The current executable ran ten trials per decoder in two starts each, in hint/archived/archived/hint order.

| Configuration | Median decision wait ms | Median generation elapsed ms |
| --- | ---: | ---: |
| Historical executable and decoder | 14.62 | 462.63 |
| Current executable with the archived decoder | 13.94 | 459.11 |
| Current executable with the current decoder and cooperative hint | 14.06 | 458.61 |

Both current configurations met the historical timings on this single prompt. Enabling the hint with the newer decoder did not further reduce decision wait in this comparison. Run `replays.benchmarks.decoder_contention.replay` with the panel and manifest from the original test. For the original-plugin arm export the decoder from commit `df8b60e`. For the other arm select the checkout's decoder and set `MUXRT_COOPERATIVE_YIELD=1`. [Current receipts](xpress/summary.json) · [Historical receipts](../../small-gpu/decoder-contention)
