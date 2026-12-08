# A decision arriving inside a Whisper encoder turn

The optional regression package splits the pretrained Whisper Tiny waveform encoder after its second encoder layer. Each half runs as a worker-owned CUDA Graph. The first graph finishes before the worker reads the live yield hint. If a competing request needs this device, the speech session saves its hidden tensor and returns a layer boundary. It restores that tensor when granted its next turn. With no hint it launches the second graph in the same dispatch. The scheduler uses its existing stage protocol for both providers. The reference model exposes the layer range and final cross-attention projection in muxrt-model-packages commit f9c7ae3. The full encoder remains available.

## Staggered foreground arrivals

An RTX 5060 Ti served one real transcription and one real CUDA decision. The harness submitted each decision 1–8 ms after the service acknowledged the speech request. Offsets alternated order across repetitions. There was no barrier inside either worker. Each arm saw 64 pairs over two independent starts, in whole/split/split/whole order. The queue column runs from service acceptance to decision dispatch. Decision latency spans the client request through its reply. Speech time spans service admission through completion.

| Provider | Encoder yields | Decision median / P95, ms | Decision queue median / P95, ms | ASR median / P95, ms |
| --- | ---: | ---: | ---: | ---: |
| Whole encoder graph | 0 / 64 | 5.02 / 8.71 | 3.44 / 7.30 | 45.02 / 46.40 |
| Two encoder graphs | 28 / 64 | 3.84 / 5.61 | 2.18 / 4.37 | 45.48 / 46.69 |

Each split start yielded 14 times. In all 28 cases the decision finished between the two encoder dispatches. At the 5 ms offset alone the decision median increased from 4.03 to 4.59 ms. Arrival after the interior checkpoint can still wait for the second graph. A separate controlled test held speech at encoder entry until the service acknowledged the decision. The trace directly observed layer completion, decision completion, and then the remainder of the encoder. Its artificial gate is excluded from the latency table.

## Four simultaneous roles

The unchanged Qwen3.5 width-three generation, Whisper streaming speech, BGE embedding and CUDA decision workload ran in the same crossover order. Both arms met all 12 audio deadlines, retained the same four grants and reproduced the frozen model outputs. All embedding coordinates matched. The scheduled-arrival P95 is the maximum of only 12 measurements per role. Only one encoder yield occurred across the two split starts. The timing differences include arrival ordering and between-start variation.

| Provider | ASR P95, ms | Embedding P95, ms | Decision P95, ms | Generation P95, ms | Generation, active tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Whole encoder | 61.92 | 16.96 | 17.34 | 418.89 | 335.98 |
| Split encoder | 54.24 | 14.88 | 15.19 | 409.08 | 336.93 |

Seven speech probes, including silence, a different language prefix, a one-token cap and a 30-second clip, reproduced complete outputs through both package paths. The updated external architecture also passed all seven with its original whole graph and original memory settings. A tensor audit interrupted three independent encodings, closed one, completed a fourth, then resumed the others in reverse order. All 13,824,000 cross-attention K/V elements from the three completed encodings matched the unbroken eager encoder exactly. The tensor audit directly exercises package state reuse. The service trial retains its single-session admission limit.

## Fixed memory and release selection

Every timed instance reserved 936 MiB GPU and 1,040 MiB host for Whisper. The old deployment default allowed 192 MiB outside the private pool. In the first split startup the driver reported 950 MiB against the 936 MiB grant and readiness failed. The split package declares 224 MiB for non-pool allocations. This shifts 32 MiB within the fixed grant. The matched timing arms both used this partition. Their private pools were 576 MiB and the driver reported 886 / 918 MiB for whole / split at readiness.

A loopback HTTP publisher served the old and new immutable releases under the same logical model name. The cached original remained eligible after publishing the new index. The test preloaded the new revision, then restarted the service with the original deployment document, which contained just the logical model, release index and startup policy. The selected plan changed revision and resolved 224 MiB from the new release. The original had resolved the 192 MiB legacy default. Both workers confirmed readiness, reported 918 MiB driver use and returned the same transcript. This test covers release selection across service starts. Twelve additional placement checks cover local, native cloud, Python cloud and fallback targets, the legacy default and an explicit zero override.

[Verified summary](summary.json) · [Raw requests, resource receipts, outputs, service digests and dispatch intervals](trials.json.gz)

## Reproduction

Use the reference Whisper package, its updated architecture implementation, the hardware-matched worker environment and the JFK audio fixture. Stage a whole provider with the same decoder settings and no encoder boundary. Keep each GPU run exclusive.

```sh
python3 -m replays.benchmarks.stage_composition.whisper_package "$SOURCE" "$SPLIT" \
  --encoder waveform-graph --encoder-boundary 2 --architecture "$WHISPER_ARCHITECTURE" \
  --decoder-turn-steps 4 --report-once
python3 -m replays.benchmarks.stage_composition.whisper_arrivals "$WHOLE" "$SPLIT" "$WAV" "$WORKER" "$MUXRT" "$ARRIVALS"
python3 -m replays.benchmarks.stage_composition.whisper_encoder_handoff "$WHOLE" "$SPLIT" "$WAV" "$WORKER" "$MUXRT" "$HANDOFF"
"$WORKER" replays/benchmarks/stage_composition/whisper_encoder_states.py "$SPLIT" "$WAV" "$STATES"
python3 -m replays.benchmarks.stage_composition.whisper_release_update "$WHOLE" "$SPLIT" "$WAV" "$WORKER" "$MUXRT" "$CLOUD"
python3 -m replays.plugins.package_pool_headroom "$MUXRT"
python3 -m replays.benchmarks.stage_composition.whisper_encoder_report
```

For matched solo speech fidelity and four-role comparisons, supply `--asr-outside-pool-mib 224` to the existing Whisper turns and decoder contention mixed harnesses. The optional package path is appropriate when urgent inference regularly arrives during encoding; the extra synchronization and second graph carry a cost for speech alone.
