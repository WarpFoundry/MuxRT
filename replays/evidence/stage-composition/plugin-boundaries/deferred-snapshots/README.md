# Stage-owned buffers at a cooperative handoff

The split speech package can bind an installed memory provider to its encoder. The release owns the graphs, writer ordering, yield points and registration of every write. The provider owns one pending reservation per reusable buffer in the activation. Sessions reserve device storage when they pause. The scheduler grants device time and accounts for memory through the existing receipts. A placement test with an encoder lacking the overwrite contract rejected the composition before launch. [Contract and provider](../../../../../docs/model-packages.md#retaining-a-device-buffer-across-a-yield) · [Placement result](summary.json)

## Buffer correctness and cost

On an RTX 5060 Ti, an uncontested pause reserved 2,304,000 bytes and copied zero bytes. Four interleaved waveforms shared one worker. One session closed while paused. Each of the other three produced all 4,608,000 cross-attention tensor elements exactly as in its independent reference. The provider recorded seven 2,304,000-byte copies across this interleaving. All four inputs also matched with the yield channel detached. The full 30-second window and a one-sample input passed. [State checks](states.json)

Two independent starts per arm ran 65 synchronized pauses each in ABBA order. The first observation of each start was discarded. Each timed result was subsequently checked against its reference. Median time to the first encoder boundary fell from 345.737 to 339.704 microseconds. Median time from resume through the final tensors fell from 5,697.858 to 5,692.710 microseconds. These measurements include the actual device work. [Individual samples](timings.json.gz)

A gated service run dispatched an urgent decision between ASR turns. The standalone Rust SDK drove the same ungated packages with the yield hint asserted. Both returned the same transcription and tokens. The SDK field `resolved_bindings` describes the catalog. The corpus and four-model service runs independently record live binding receipts. The SDK run emitted 20 CUDA allocator warnings about uncaptured frees during teardown across both releases. [SDK and service results](sdk-and-service.json)

## Four models sharing one GPU

Eight starts followed control, retained, retained, control, retained, control, control, retained order. Each arm served 24 coincident arrivals per role. The other three releases, device and host grants, controller, CPU affinity, inputs and output budgets matched. Both configurations reproduced the fixed generation, ASR and decision controls, passed embedding tolerance and cancellation, and met all 120 ms speech deadlines. P95 is measured from scheduled arrival through completion.

| Metric | Control | Retained |
| --- | ---: | ---: |
| Speech P95, ms | 37.69 | 35.57 |
| Decision P95, ms | 12.69 | 11.95 |
| Embedding P95, ms | 14.29 | 13.41 |
| Generation P95, ms | 370.79 | 371.12 |
| Generation tokens per active second | 362.40 | 364.21 |

The P95 decision overlapped different peers in the two arms. The control overlapped generation prefill for 6.47 ms. The candidate overlapped speech for 5.30 ms. Both overlapped embedding. The final candidate start reached zero of five workload records across 424 matching historical starts. The device-level timing above isolates the saving from buffer retention. [Raw mixed trials](mixed.json.gz) · [Pooled metrics and queue overlaps](mixed-comparison.json)

## Frozen speech corpus

The 73 LibriSpeech clips ran twice per release in each crossover, with identical token counts, finish reasons, output hashes and grants. The token cap governs the decoder work within one dispatch. Comparing caps is a separate change from selecting the encoder memory provider. Entries show the two service medians in milliseconds.

| Decoder cap | Control | Retained |
| --- | ---: | ---: |
| 4 | 22.586 / 23.244 | 23.222 / 23.392 |
| 24 | 20.673 / 21.735 | 19.828 / 20.268 |

The best preceding matched median was 19.825558 ms. Retention remains opt-in. [Cap 4 trials](corpus.json.gz) · [Cap 4 comparison](corpus-history.json) · [Cap 24 trials](wide-corpus.json.gz) · [Cap 24 comparison](wide-corpus-history.json)

## Other package families and device routes

- Qwen 0.8B, 4B and 8B kept their original releases and grants for the short and long language panels. All 388 output token sequences matched. The twelve decode and whole-request rates fell 0.057 to 0.677 tok/s below their respective archived highs at the displayed precision. [Rate comparisons](language.json) · [Request traces and activation receipts](language/)
- The 3B Omni Thinker bound the installed turn provider to its text stage. Image, audio and combined inputs matched ordinary greedy generation. Two overlapping sessions also matched. [Omni service receipts](omni.json.gz)
- Four CUDA diffusion activations ran 38 solo inputs each plus overlapping requests. Six cases per activation also ran through the standalone SDK. Image digests matched the independent reference with single and grouped denoising steps. The CUDA allocator emitted teardown warnings in this replay too. [Diffusion service and SDK receipts](diffusion.json.gz)
- With a terminal NPU request in flight, the foreground request reached the CPU reference route and cooperative work yielded after its first step. The physical NPU request completed within the fixture's numerical tolerance. This exercises device routing independently of the CUDA speech provider. [NPU and CPU dispatch intervals](npu.json)

Omni and diffusion used their respective checkpoint-compatible Python environments. An initial trial with the language worker failed Omni image-processor setup and lacked the diffusion dependency. The recorded runs used the dedicated workers. The native package catalog, delayed worker-replacement replies, stage entrypoints, activation rollback and optional buffer tests also passed. The Rust workspace passed 210 tests and the SDK build without the scheduler passed 22, with overlapping coverage. [Test counts](summary.json)

## Reproduction

From the repository root, set `WHISPER_TINY` to the source ABI package and `SPLIT` to the existing split speech package. Set `WAV`, `PARQUET` and `WORKER` to the frozen speech clip, LibriSpeech shard and CUDA worker interpreter. Use a fresh output directory for each cap. Run each GPU benchmark serially.

```bash
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
bench=tests.benchmarks.stage_composition
for arm in control retained; do
  options=()
  if [ "$arm" = retained ]; then options+=(--deferred-snapshot); fi
  python3 -m "$bench.whisper_package" "$WHISPER_TINY" "$OUT/$arm" \
    --architecture "$SPLIT/worker/whisper.py" --decoder-graph "$SPLIT/worker/whisper_decode_graph.py" \
    --encoder waveform-graph --encoder-boundary 0 --encoder-boundary 2 --report-once \
    --decoder-turn-steps "${CAP:-4}" --outside-pool-mib 384 "${options[@]}"
  "$WORKER" -m "$bench.whisper_encoder_states" "$OUT/$arm" "$WAV" "$OUT/$arm.json"
done
python3 -m "$bench.whisper_encoder_handoff" "$OUT/control" "$OUT/retained" "$WAV" "$WORKER" \
  target/release/muxrt "$OUT/gated.json" --control-phase asr_encoder_input \
  --split-phase asr_encoder_input --sdk target/release/examples/stream_input
python3 -m "$bench.whisper_decoder_corpus" "$PARQUET" "$OUT/control" "$OUT/retained" "$WORKER" \
  target/release/muxrt "$OUT/corpus.json.gz"
```

The state harness also accepts `--detached` and `--timed-repeats 65`. The four-role crossover uses the [coincident-arrival benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) with package defaults, six arrivals per role, workers on CPUs 0–7 and the package's ASR outside-pool allowance.
