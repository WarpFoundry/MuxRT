# Two encoder profiles from one release

The deployment in this test selects two named profiles of one model revision on the same RTX 5060 Ti. Each profile selects its encoder from the package manifest. Both bind the same decoder, token selection and turn-report providers. The package owns the CUDA graphs and waveform storage. The service sees two executable plans with different session limits. [Deployment example](../../../../../docs/deployment.md) · [Test driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_window_profiles.py)

The padded profile admits one session and reserves 936 MiB of GPU memory and 1,040 MiB of host memory. The compact profile admits two and reserves 968 and 1,056 MiB respectively. The extra session accounts for the grant difference. Both produce the reference transcript. Stopping the padded worker releases its grant while two compact streams are live. Cancelling one of those streams leaves the other able to finish with the same 23 tokens as the one-shot call. At shutdown PyTorch warned about freeing graph-captured allocations. Both service workers exited and the final grant ledger was empty.

## Transfer and output checks

The compact provider transfers the valid FP32 waveform and clears the stale suffix of a reusable device window when the next input is shorter. At 16 kHz a one-second input transfers 64,000 bytes, compared with 1,920,000 for the padded provider. An eleven-second input transfers 704,000 bytes. The graph still processes a full window. With interleaved inputs, cancellation, and a full window immediately followed by one sample, completed encoder outputs matched the independently padded reference in all 4,608,000 elements per output. [Tensor and transfer receipts](encoder-state.json)

On the pinned LibriSpeech validation shard, all 73 utterances reproduced their output hashes, termination reasons and token counts at all four starts. The padded provider's median request latencies were 22.38 and 23.77 ms. The compact provider's were 23.48 and 21.96 ms. The best of 56 matching earlier starts was 19.83 ms. The variants each received the same one-session grant for this comparison. [Corpus rows](corpus.json.gz) · [Matched historical medians](corpus-comparison.json)

## Shared GPU measurements

The timing runs activated one encoder variant per speech worker with identical session limits. The two-profile deployment above measures independent ownership. Each timing crossover used padded, compact, compact, padded start order. The final runs used the same controller binary for both arms, bound all workers to CPU cores 0–7 and replayed coincident ASR, generation, embedding and decision requests. Each profile had twelve observations per role, so nearest-rank P95 is the largest observation. Every speech response met its 120 ms deadline. The other packages, fixed grants and frozen outputs were checked across starts. [Four-model service traces](mixed.json.gz) · [Per-start and pooled values, tail attribution and historical records](mixed-comparison.json)

| Final controller | Padded | Compact |
| --- | ---: | ---: |
| ASR P95, ms | 34.24 | 33.85 |
| Decision P95, ms | 12.23 | 10.80 |
| Embedding P95, ms | 15.39 | 12.97 |
| Generation P95, ms | 368.46 | 370.57 |
| Generation tokens per active second | 363.06 | 362.89 |

The compact decision at P95 waited 6.32 ms for dispatch, including 4.35 ms overlapping embedding work. Generation and embedding also contributed to the slowest requests of other roles. The last compact start reached 0/5 historical records across 338 comparable starts. An earlier controller crossover reversed the direction of the ASR and embedding changes. Both experiments support keeping the compact implementation selectable. [Earlier raw crossover](screen.json.gz) · [Earlier comparison](screen-comparison.json)

A separate two-model test staggered the decision request by 1–8 ms after the service accepted speech. With 64 arrivals per arm, median decision latency fell from 2.93 to 2.64 ms and P95 from 4.34 to 4.24 ms. Speech service P95 moved from 28.00 to 28.22 ms. This test and the LibriSpeech runs used the controller from `e9998b1`. [Arrival timelines](arrivals.json.gz) · [Arrival summary](arrivals-summary.json)

## Cross-family qualification

With either the local directory or the loopback release index, a request naming only the model went to the compact worker while the padded session was occupied. With both compact sessions occupied, the request went to the padded worker. The standalone Rust SDK loaded each profile from each source and reproduced its service output. [Profile bindings, selected routes, grants and SDK binary](profiles.json)

The six frozen Qwen 0.8B, 4B and 8B language panels matched all 388 requests. 2/12 generation rates reached their previous maxima. The largest relative shortfall was 0.146%. Each trace carries a controller and content digest. [Matched prior rates](language.json) · [Panel traces and receipts](language)

The Intel NPU graph and CPU replica shared the host. While the NPU worker was busy, the background CPU worker yielded after one of eight units so that the CPU replica could serve the foreground request. The opaque INT8 4B release matched six chat outputs and the archived next-token result. CUDA diffusion and multimodal results, together with the interrupted and replacement CUDA worker receipts, are recorded for the same controller. The stage entrypoint, task runner and activation reload suites passed 24 tests. The local multi-profile placement regression also passed. The full Rust workspace passed 198 tests. The standalone SDK library also passed 11 tests with service features disabled. [Device replays](devices.json.gz) · [Build identities](build.json)

## Reproduction

Build the controller and offline SDK from the repository root. Set `PADDED` to the prepared Whisper package with encoder boundaries at input and layer two, and `BASE` to its source Whisper checkpoint package. Choose a fresh output path for `COMPACT`. Set `WORKER` to the model interpreter or wrapper and `WAV` to the JFK fixture used by the integration tests.

```sh
cargo build --release --locked -p muxrt --bin muxrt
cargo build --release --locked -p muxrt --no-default-features --example stream_input
export PYTHONPATH="$PWD:$PWD/src"
python3 -m replays.benchmarks.stage_composition.whisper_package \
  "$BASE" "$COMPACT" --encoder waveform-graph --encoder-boundary 0 --encoder-boundary 2 \
  --decoder-turn-steps 4 --report-once --outside-pool-mib 384 --compact-waveform \
  --architecture "$PADDED/worker/whisper.py" --decoder-graph "$PADDED/worker/whisper_decode_graph.py"
python3 -m replays.benchmarks.stage_composition.whisper_window_profiles \
  "$PADDED" "$COMPACT" "$WORKER" target/release/muxrt "$WAV" local.json \
  --sdk target/release/examples/stream_input
python3 -m replays.benchmarks.stage_composition.whisper_window_profiles \
  "$PADDED" "$COMPACT" "$WORKER" target/release/muxrt "$WAV" index.json \
  --sdk target/release/examples/stream_input --index
```
