# Yielding after Whisper feature extraction

The experimental encoder provider captures log-mel extraction separately from input convolution. When the host signals a waiting peer, the worker can retain the spectrogram in the session, return progress and later restore it before convolution. The same service binary and default interactive policy ran both packages. The only changed stage binding was the encoder forward. [Package builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_package.py) · [Encoder implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_encoder_turns.py)

## Handoff and session ownership

On the RTX 5060 Ti the gated decision request ran immediately after the feature stage, followed by the rest of the encoder. The control yielded after input convolution. Both produced the same transcript and decision. The gate establishes ordering. Its one request per arm cannot estimate tail latency. [Service event order](gated.json)

Four distinct waveforms reused the same graph buffers. The suspended feature stage retained 960,000 bytes on the GPU per paused session. One session was cancelled. Each completed encoding matched all 4,608,000 cross-attention elements from the eager reference. With the scheduling channel detached, the four runs had zero explicit stream synchronization calls in the turn iterator. [Per-session results](states.json) · [Interleaving test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_encoder_states.py)

## Four workloads on one GPU

Qwen generation, Whisper streaming ASR, BGE embedding and a two-class CUDA decision probe shared one GPU. The default interactive policy, fixed grants, four package roles, worker affinity and inputs were held constant. The trials alternated packages in ABBA and BAAB order. Each arm contained four service starts with six coincident arrivals per role per start. Response times run from scheduled arrival to completion. [Raw service traces](mixed.json.gz) · [Pooled values, per-start values and queue timelines](mixed-comparison.json)

| Metric | Existing encoder | Feature handoff |
| --- | ---: | ---: |
| asr P95 (ms) | 35.95 | 35.11 |
| decision P95 (ms) | 10.76 | 11.97 |
| embedding P95 (ms) | 11.86 | 13.97 |
| generation P95 (ms) | 371.23 | 370.11 |
| Generation tokens per active second | 361.86 | 361.99 |

Both arms met every 120 ms speech deadline and reproduced the frozen outputs. The feature boundary appeared in five measured turns. The candidate decision at P95 overlapped generation prefill for 6.19 ms and embedding for 2.33 ms. One different decision waited 7.63 ms during a turn that ended at the new feature boundary. The trace measures the entire service turn, including worker and transport time. These results support keeping the provider optional. The final candidate start reached 0/5 historical records across 370 comparable starts. [Historical comparison](mixed-history.json)

## Frozen speech corpus

Both providers ran all 73 clips in the pinned LibriSpeech validation shard twice in crossover order. Output hashes, token counts, finish reasons and fixed grants matched the historical control. Candidate medians were 23.36 ms and 22.62 ms, compared with 23.54 ms and 22.44 ms for the control. The prior best start measured 19.83 ms. [Per-utterance receipts](corpus.json.gz) · [Historical matches](corpus-comparison.json)

## Reproduction

Use the existing split encoder package as the source of the staged architecture and decoder graph. Run the commands from the repository root with the same small-GPU asset directories used by the four-task replay. The benchmark process needs DuckDB and ffmpeg for the corpus. The real worker uses its own Python environment.

```bash
export PYTHONPATH="$PWD/src:$PWD"
for profile in control features; do
  options=()
  if [ "$profile" = features ]; then options+=(--feature-handoff); fi
  python3 -m replays.benchmarks.stage_composition.whisper_package "$WHISPER_TINY" "$OUT/$profile" \
    --architecture "$SPLIT/worker/whisper.py" --decoder-graph "$SPLIT/worker/whisper_decode_graph.py" \
    --encoder waveform-graph --encoder-boundary 0 --encoder-boundary 2 --report-once \
    --decoder-turn-steps 4 --outside-pool-mib 384 "${options[@]}"
done
python3 -m replays.benchmarks.stage_composition.whisper_encoder_handoff "$OUT/control" "$OUT/features" \
  "$WAV" "$WORKER" target/release/muxrt "$OUT/gated.json" \
  --control-phase asr_encoder_input --split-phase asr_features
```

The mixed replay uses the Qwen interactive position-table release and numeric-JSON BGE, with package-default turns, coincident arrivals, 120 ms audio target, package ASR non-pool allowance, cores 0 through 7 and the interactive scheduler. [Replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) · [Frozen corpus driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_decoder_corpus.py)
