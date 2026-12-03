# Speech decoder stages and cooperative turn size

The control uses a waveform encoder graph, resident Whisper Tiny FP32 weights and a four-token decoder turn with one worker report per turn. Each comparison changes one package choice. MuxRT owns the fixed grant and the 42 ms service slice. The package checks a live yield hint between tokens. CUDA jobs ran serially on the RTX 5060 Ti.

## Cross-attention graph

The experiment captures one cross-attention and feed-forward graph per decoder layer for a single token. Self-attention KV remains in the speech session. Captured cross-attention inputs refresh when the session's encoder tensors change. The experimental provider and builder are retained on local branch `experiment/whisper-cross-attention-graph` at `46dbba8`.

At the legacy 192 MiB outside-pool setting, the candidate failed its startup check at 1,046 MiB against a 936 MiB GPU grant. The qualification used 320 MiB outside the pool in both arms, giving each a 480 MiB pre-backed pool and the same 936 MiB total grant. The driver reported 790 MiB for the control and 918 MiB for the graph after boundary warm-up. Both answered all seven boundary cases identically, including silence, a one-token cap and a 30-second clip.

The separate corpus replay used all 73 utterances from one LibriSpeech speaker in three chapters, with two warmed service starts per arm in crossover order. Every complete response matched its control, including text, tokens and finish reason. Median/P95 end-to-end latency was 37.14/74.52 ms for eager execution and 36.98/74.13 ms for the graphs. Total observed request time was 6.073/6.077 seconds respectively. These results measure implementation fidelity and latency on English speech.

Eight four-model starts contributed 24 simultaneous requests per role in each arm. Speech P95 moved from 56.71 to 56.41 ms and decision P95 from 17.31 to 14.55 ms. Generation throughput moved from 336.25 to 335.63 tok/s and its P95 from 410.37 to 412.06 ms. Median final-chunk speech dispatch occupancy increased from 44.38 to 44.85 ms. All responses matched and every audio deadline held. The mixed results and extra graph headroom support keeping this implementation experimental. [Summary](cross-graph-summary.json) · [Per-utterance observations](cross-graph-corpus.json.gz) · [Streaming traces](cross-graph-mixed.json.gz) · [Boundary and memory receipts](cross-graph-fidelity.json)

## Reproduction

The [corpus driver](../../../../benchmarks/stage_composition/whisper_decoder_corpus.py) verifies the pinned shard digest, reads its FLAC data with DuckDB and uses ffmpeg to decode 16 kHz mono PCM. The runner accepts the shard, control package, candidate package, worker interpreter, service executable and compressed output path. Use `--asr-outside-pool-mib 320` for the graph comparison. Dataset tools run in the benchmark process. The package worker uses its own environment. [Pinned LibriSpeech validation shard](https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/blob/5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet)

For the mixed replay use the [four-role driver](../../../../benchmarks/decoder_contention/mixed.py), width-three INT4 MTP, coincident arrivals, a 120 ms audio target and the same outside-pool setting as the corresponding solo run. Each arrival includes generation, streaming ASR, embedding and decision. Audio and peer P95 cover scheduled arrival through completion. Generation throughput uses active request time.
