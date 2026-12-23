# Whisper prefix graph and activation-owned probes

The Whisper release can capture greedy decoder initialization for a declared prompt width during startup. The decoder uses fresh language tokens and current encoder output on each replay. It retains the existing token graph and its exclusive cache lease. A different prompt width uses eager initialization. A second live utterance still uses private decoding state. The selected prefix provider was built from reference-model package commit `15da78c`. Graphs are instance-local. The dispatcher receives the same scheduling boundaries as before.

The common Python worker now snapshots legacy readiness callbacks at load. Otherwise a callback could replace itself in the runner's dictionary and send a second startup case to a different implementation. The protocol regression exercises both a plain runner and a runner with a device backing receipt. [Activation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/activation.py) · [Regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/activation_reload.py)

## Decoder initialization

Each of four fresh processes warmed ten rounds, then measured 80 starts per input in rotating order. Audio, fixed reference outputs, package and device were loaded before timing. Each measurement spans constructing the token iterator through reading its first token on the host. Values are medians of the two per-start medians for each arm, in microseconds. The allocator used cudaMallocAsync. The baseline is the previously selected speech package.

| Input | Baseline µs | Prefix graph µs |
| --- | ---: | ---: |
| English, four tokens | 1281.4 | 1201.8 |
| Chinese, four tokens | 1282.8 | 1203.6 |
| Three tokens, eager path | 1290.0 | 1302.7 |

The graph's startup probe confirmed the first predicted token and position against eager initialization before accepting requests. Graph ownership, the last valid position (447), cancellation followed by reacquisition, and independent overlapping decoders all passed. These comparisons include both output tokens and the shorter prompt path. [Per-start samples, readiness and state checks](timed-states.json.gz) · [Benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_sequence_sessions.py)

## Complete requests

The fixed LibriSpeech shard contained 73 accepted utterances. Four serial service starts (old, graph, graph, old) reproduced the same output digests, stopping reasons and token counts for all utterances. The median full-request times on the two original starts were 21.49 and 22.16 ms. Graph starts measured 22.44 and 21.68 ms. The best of 40 matched historical starts was 21.54 ms. The optional package targets first-token latency. The default deployment continues to use the existing speech release. [Corpus trials](corpus.json.gz) · [Historical comparison](corpus-history.json)

Four separate SDK processes reproduced the same output. PyTorch logged ten warnings per process about freeing captured allocations during teardown in both arms. Each SDK exited successfully, and the driver reported 15,609 MiB free and the same compute-process inventory before and after every run. [Per-process memory and warnings](teardown.json)

A service and offline SDK ran the same input through the selected release. The service also rejected an out-of-range capture width before inference. The previous worker kept its PID, fixed grant and output across the failed startup. [Output digest, readiness and grants](sdk-service.json)

## Shared GPU

The crossover used the same binary, device, fixed grants, input schedules and CPU affinity. Only the speech package revision and its decoder provider changed. Four runs compared packages before the common callback ownership fix. The activation run then exercised the selected package with the fix. Each start verified six simultaneous arrivals per role against isolated controls, cancellation, exact transcripts and generated IDs, and identical embedding vectors. Every speech deadline held. Each per-start P95 is the maximum of six requests. The historical extremes below are taken independently over 180 matching earlier starts. [Raw arrivals and turn traces](mixed.json.gz) · [Records and sources](mixed-history.json)

| Start | Active generation tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| candidate-first | 363.28 | 33.29 | 367.76 | 9.25 | 9.55 |
| control-first | 361.50 | 34.71 | 370.13 | 12.89 | 13.19 |
| control-last | 362.39 | 37.31 | 371.14 | 10.93 | 11.48 |
| candidate-last | 362.35 | 37.84 | 370.52 | 10.57 | 11.06 |
| candidate-activation | 363.01 | 34.66 | 367.50 | 12.17 | 12.47 |
| Prior best | 366.54 | 29.23 | 364.82 | 6.26 | 4.58 |

## Other workloads

The unchanged 0.8B, 4B and 8B language releases matched all 388 frozen sequences with the activation change. 0/12 rates reached their respective archived highs. Each cell reports the current / historical rate in tokens per second. [Reference comparison](language-report.json) · [Service traces and receipts](language)

| Deployment | Requests | Decode | Whole request |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 366.87 / 367.15 | 351.78 / 352.00 |
| 08b-short | 48 | 372.34 / 373.29 | 335.63 / 337.13 |
| 4b-long | 64 | 124.66 / 124.72 | 119.56 / 119.62 |
| 4b-short | 42 | 250.05 / 250.16 | 219.29 / 219.46 |
| 8b-long | 64 | 112.26 / 112.27 | 105.39 / 105.42 |
| 8b-short | 42 | 217.75 / 217.95 | 188.45 / 188.59 |

On the Intel NPU, the SDK and service reproduced the three-step denoiser. The worker held its 145 MiB shared host grant and reported three backed graphs. With only 100 MiB available an additional instance was refused and the existing instance returned its reference output. [NPU stages](npu.json) · [Shortfall and running peer](npu-denial.json)

The Omni Thinker bound separate audio, text and vision stages. It reproduced the archived image, audio and combined outputs, including overlapping image and audio requests. [Multimodal replay](omni.json.gz)

## Reproduce the selected release

Use the reference model package checkout at commit `15da78c` and a previously unstaged Whisper package. The builder links the unchanged weights on the same filesystem. Choose an unused destination. To measure the original control, use the existing `Whisper-Interactive-Encoder-0-2` package.

```sh
python3 -m replays.benchmarks.stage_composition.whisper_package \
  "$BASE_WHISPER" "$NEW_PACKAGE" --encoder waveform-graph \
  --encoder-boundary 0 --encoder-boundary 2 --decoder-turn-steps 4 --report-once \
  --architecture "$ENCODERS/whisper.py" --decoder-graph "$ENCODERS/whisper_decode_graph.py" \
  --decoder-prefix-width 4
"$WORKER" -m replays.benchmarks.stage_composition.whisper_sequence_sessions \
  "$NEW_PACKAGE" "$JFK_WAV" "$OUTPUT" --timed-starts 80
```
