# Speech decoder stages and cooperative turn size

The control uses a waveform encoder graph, resident Whisper Tiny FP32 weights and a four-token decoder turn with one worker report per turn. Each comparison changes one package choice. MuxRT owns the fixed grant and the 42 ms service slice. The package checks a live yield hint between tokens. CUDA jobs ran serially on the RTX 5060 Ti.

## Cross-attention graph

The experiment captures one cross-attention and feed-forward graph per decoder layer for a single token. Self-attention KV remains in the speech session. Captured cross-attention inputs refresh when the session's encoder tensors change. The experimental provider and builder are retained on local branch `experiment/whisper-cross-attention-graph` at `46dbba8`.

At the legacy 192 MiB outside-pool setting, the candidate failed its startup check at 1,046 MiB against a 936 MiB GPU grant. The qualification used 320 MiB outside the pool in both arms, giving each a 480 MiB pre-backed pool and the same 936 MiB total grant. The driver reported 790 MiB for the control and 918 MiB for the graph after boundary warm-up. Both answered all seven boundary cases identically, including silence, a one-token cap and a 30-second clip.

The separate corpus replay used all 73 utterances from one LibriSpeech speaker in three chapters, with two warmed service starts per arm in crossover order. Every complete response matched its control, including text, tokens and finish reason. Median/P95 end-to-end latency was 37.14/74.52 ms for eager execution and 36.98/74.13 ms for the graphs. Total observed request time was 6.073/6.077 seconds respectively. These results measure implementation fidelity and latency on English speech.

Eight four-model starts contributed 24 simultaneous requests per role in each arm. Speech P95 moved from 56.71 to 56.41 ms and decision P95 from 17.31 to 14.55 ms. Generation throughput moved from 336.25 to 335.63 tok/s and its P95 from 410.37 to 412.06 ms. Median final-chunk speech dispatch occupancy increased from 44.38 to 44.85 ms. All responses matched and every audio deadline held. The mixed results and extra graph headroom support keeping this implementation experimental. [Summary](cross-graph-summary.json) · [Per-utterance observations](cross-graph-corpus.json.gz) · [Streaming traces](cross-graph-mixed.json.gz) · [Boundary and memory receipts](cross-graph-fidelity.json)

## Eight-token turns

A second experiment kept the eager decoder and changed the maximum from four to eight tokens per service turn. Both arms reserved 936 MiB on CUDA and 1,040 MiB on the host, with 192 MiB of outside-pool headroom. Each package still checked the yield hint and remaining time between tokens. The eight-token package used the experiment loader with the cross-attention provider unselected. Its startup receipt selected only the waveform encoder, greedy selection and turn-report stages.

| Measurement | Four tokens | Eight tokens |
|---|---:|---:|
| Solo speech median / P95, ms | 36.39 / 75.08 | 35.77 / 73.42 |
| Total time for 146 solo requests, s | 6.078 | 5.836 |
| Final audio chunk dispatch count at coincident arrivals | 7 | 4 |
| Four-role audio P95, ms | 54.88 | 51.22 |
| Four-role generation P95, ms | 409.12 | 405.72 |
| Active generation, tok/s | 338.11 | 338.97 |
| Four-role embedding / decision P95, ms | 17.96 / 14.43 | 18.25 / 17.14 |

Both profiles returned identical complete responses on all 73 utterances twice, the seven boundary probes and the four-role replay. Each four-role group includes 24 arrivals per role and zero audio deadline misses. A separate two-model replay injected a high-priority decision at eight offsets from 12 to 40 ms after speech admission. Each profile served 64 decisions over two starts. The median/P95 decision response fell from 3.25/4.36 to 2.98/4.15 ms. Based on first-dispatch queue time, 63 of 64 control arrivals and all 64 candidate arrivals fell within a speech decode or final turn. Decision queue P95 on that subset was 1.78 / 1.73 ms. These decision measurements use a different arrival distribution from the coincident four-role panel.

An independent crossover changed only `decoder_turn_steps` in the original control manifest. The two packages shared every declared implementation and weight file. With 12 arrivals per role per arm, audio P95 fell from 55.54 to 53.20 ms, generation P95 from 409.14 to 407.75 ms and decision P95 from 19.61 to 17.62 ms. Embedding P95 increased from 19.31 to 21.09 ms. Every audio deadline and output check passed. [Manifest-only confirmation](manifest-only-summary.json) · [Traces](manifest-only-trials.json.gz)

Use `--encoder waveform-graph --decoder-turn-steps 8 --report-once` in the Whisper package builder. The [staggered decision driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_arrivals.py) accepts the measured offsets and `--asr-outside-pool-mib 192`. [Summary](eight-steps-summary.json) · [Corpus timings](eight-steps-corpus.json.gz) · [Four-model traces](eight-steps-mixed.json.gz) · [Boundary outputs](eight-steps-fidelity.json) · [Staggered decisions](decoder-arrivals-summary.json) · [Decision traces](decoder-arrivals.json.gz)

## Reproduction

The [corpus driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/whisper_decoder_corpus.py) verifies the pinned shard digest, reads its FLAC data with DuckDB and uses ffmpeg to decode 16 kHz mono PCM. The runner accepts the shard, control package, candidate package, worker interpreter, service executable and compressed output path. Use `--asr-outside-pool-mib 320` for the graph comparison. Dataset tools run in the benchmark process. The package worker uses its own environment. [Pinned LibriSpeech validation shard](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/blob/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet)

For the mixed replay use the [four-role driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py), width-three INT4 MTP, coincident arrivals, a 120 ms audio target and the same outside-pool setting as the corresponding solo run. Each arrival includes generation, streaming ASR, embedding and decision. Audio and peer P95 cover scheduled arrival through completion. Generation throughput uses active request time.
