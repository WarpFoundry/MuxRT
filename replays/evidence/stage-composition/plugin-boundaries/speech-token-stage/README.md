# A speech decoder stage and an independently bound embedding tokenizer

The speech release exposes a token-sequence slot inside its decoder. Its existing waveform encoder, scheduling turns, EOS handling and output protocol keep their own responsibilities. The provider registers a startup probe. Under the fixed grant it captures an incremental CUDA graph, runs it at the last supported decoder position and reports 448 decoder positions and 1,500 cross-attention positions. The model package leases the graph's KV storage to one utterance. An overlapping utterance gets private eager state until it finishes. Closing a suspended utterance makes the graph available to the next one. Stage selection and graph preparation occur in the worker. Each accepted token still provides a legal scheduling boundary.

A separate BGE release binds its host input preparation by a release entrypoint. The callable is shared by ordinary steps, scheduler batches and optional row turns. A package can select this tokenizer without declaring a row scheduler. The original tokenizer entry and the existing row-only release remain usable. The two new providers require no model-specific branches in the engine. The implementation of the speech model and its attention kernel lives in the external model package repository.

## Results on one RTX 5060 Ti

The installed comparison used six coincident arrivals each for generation, ASR, embeddings and decisions. It matched the previous runs on CPU affinity, per-role submission schedule, audio, generation length, priorities, time slice and fixed grants. With six arrivals per role, nearest-rank P95 is that role's slowest request.

| Metric | Installed release | Previous best over 28 matched starts |
| --- | ---: | ---: |
| Speech P95, ms | 32.77 | 48.29 |
| Generation P95, ms | 369.10 | 383.61 |
| Embedding P95, ms | 11.76 | 7.29 |
| Decision P95, ms | 12.09 | 6.60 |
| Generation tokens per active second | 363.27 | 358.94 |

The installed replay cleared three historical records. Every audio response met the 120 ms deadline. Transcripts, generated tokens and decisions reproduced the controls, cancellation succeeded, and the physical grants remained fixed. At the worst embedding and decision arrivals, the first encoder segment occupied roughly 6.0 ms and 5.4 ms of their respective waits. [Installed trace](mixed.json.gz) · [Record sources](mixed-history.json) · [Controlled screens and per-start results](comparison.json) · [Raw crossover traces](crossovers.json.gz)

In the LibriSpeech control/candidate/candidate/control replay, all 73 utterances retained their token counts, termination reasons and output hashes at all four starts. Median request latency was 35.30 and 35.69 ms for the controls, and 22.20 and 23.35 ms for the installed candidate. Both candidate starts improved on the 34.93 ms best median among 22 earlier matched starts. All speech instances used a 936 MiB GPU grant and a 1,040 MiB host grant. [Corpus traces](corpus.json.gz) · [Matched medians](corpus-summary.json)

The graph using the original attention operation had no consistent speed benefit. Single-query attention inside the decoder was the expensive part. The selected CUDA implementation divides time into independent tiles, computes FP32 softmax statistics in each, and combines the partial outputs. It uses a resident query buffer compatible with the worker's private asynchronous CUDA allocator. On reference probes including masked prefixes, partial tiles and full audio, the maximum absolute attention difference was 7.16e-7 or less. Two interleaved languages and different audio inputs kept separate token streams. One sequence was checked through position 447. The additional speech cases exercised silence, a single output token, another language, a 30-second input and repeated audio. [State, attention and cancellation](sessions.json) · [Startup, speech cases and grants](speech-turns.json)

The service and offline SDK returned identical outputs for both installed packages. The tokenizer-only release exercised ordinary and batched requests with no row-turn slot. Seven embedding shapes preserved token counts and vector order. Their largest absolute difference from the reference was below 1.5e-7. Both baseline and candidate Whisper SDK runs logged the same nine PyTorch warnings about freeing captured allocations during teardown. Both processes exited successfully. [SDK receipts and local deployment names](sdk.json) · [Tokenizer routing](tokenizer-routes.json) · [Independent slot](tokenizer-without-row-turns.json) · [Embedding comparisons](embedding-fidelity.json)

A separate encoder crossover changed only the legal handoff from after layer two to after layer one. Across twelve arrivals per role per arm, the one-layer and two-layer policies measured 14.44 and 12.82 ms embedding P95, 10.08 and 10.29 ms decision P95, and 41.08 and 36.16 ms speech P95. The published configuration keeps the two-layer policy. [Encoder handoff crossover](encoder-boundaries.json) · [Per-request traces](encoder-boundaries.json.gz)

A separate controller experiment retained up to four idle socket handlers. On two starts per arm its pooled embedding and decision P95 were 15.39 and 14.21 ms, versus 9.27 and 8.14 ms with the shipping controller. The installed measurements use the original controller. The unchanged binary and unchanged language releases were also used for the [six-panel generation qualification](../provider-readiness/README.md). [Experimental diff](idle-handler-experiment.patch)

## Reproduction

The external model package commits introducing the sequence interface, CUDA provider and embedding preparation hook are `f2e7d5d`, `0b18b89` and `dfa75f2`. From the engine repository, set `MODELS` to the package store and `ENCODERS` to the external repository's encoders directory. Choose unused output directories when staging a release.

```sh
python3 -m replays.benchmarks.stage_composition.whisper_package \
  "$MODELS/whisper-tiny" "$NEW_SPEECH" --encoder waveform-graph \
  --encoder-boundary 2 --decoder-turn-steps 4 --report-once \
  --architecture "$ENCODERS/whisper.py" --decoder-graph "$ENCODERS/whisper_decode_graph.py"
python3 -m replays.benchmarks.stage_composition.embedding_package \
  "$MODELS/bge-small-zh-v1.5" "$NEW_EMBEDDING" "$ENCODERS/bge.py" --shape 4 32 \
  --row-shape 4 352 --cls-min-positions 2048 --shared-tokenizer --yield-after-prepare
python3 -m replays.benchmarks.decoder_contention.historical_rates replays/evidence \
  replays/evidence/stage-composition/plugin-boundaries/speech-token-stage/mixed.json.gz --require-highs
```

The strict check exits unsuccessfully for the remaining embedding and decision latency records.
