# Speech handoff with fixed model instances

An optional Whisper Tiny package splits its waveform encoder after layer two. The audio request retains device state across a yield. A competing decision can finish before the second half of the encoder runs. The decoder, token policy and fixed grant stay the same across the three encoder choices.

## Decisions arriving inside the encoder

Two starts per arm used 64 staggered decision and speech pairs per arm. Decision arrivals were offset from the speech submission by one to eight milliseconds. Percentiles below use inclusive interpolation. Device dispatch and finish timestamps establish which decisions actually completed within a yield.

| Encoder | Decision median / P95 ms | Decision queue P95 ms | Audio service median / P95 ms | Decisions completed inside encoder yield |
| --- | ---: | ---: | ---: | ---: |
| Whole | 5.10 / 8.62 | 6.88 | 45.56 / 46.81 | 0 / 64 |
| After layer one | 3.63 / 6.14 | 4.14 | 45.34 / 46.48 | 20 / 64 |
| After layer two | 3.68 / 5.77 | 3.86 | 45.44 / 46.99 | 28 / 64 |

A separate four-model workload issued short embedding, decision, generation and speech requests together. Whole/layer-one/layer-two decision P95s were 19.46/14.39/13.01 ms. Speech P95s were 52.88/56.92/49.98 ms and active generation was 348.88/348.42/349.06 tokens/s. All 36 speech arrivals met the 120 ms deadline. Only zero, two and one audio chunks respectively yielded inside the encoder. These small samples cannot assign the full wall-time differences to handoff. [Staggered summaries](staggered-summary.json) · [Staggered events](staggered-starts.json.gz) · [Four-role summary](mixed-summary.json) · [Four-role events](mixed-starts.json.gz)

## Output, state and deployment

Six service starts transcribed the same 73 utterances from one speaker. Each returned transcript, token sequence and finish reason matched the frozen output digest for its utterance. Whole/layer-one/layer-two had median 37.25/36.41/36.05 ms, P95 76.68/73.17/71.88 ms and total client time 6.134/5.939/5.881 s summed across both starts per arm. An earlier control finished in 5.815 s. A separate layer-one state check compared 13,824,000 cross-attention cache elements after interleaving and cancelling sessions. Every checked element matched. [Corpus summary](corpus-summary.json) · [Utterance receipts](corpus-starts.json.gz) · [State comparison](layer-one-states.json)

The installed layer-two package reproduced the tested package manifest and all declared file digests. It passed seven separate boundary comparisons against the whole encoder, including silence, maximum-length audio and two languages. A local artifact server also exercised the cloud release path. Before preloading, the deployment preferred the cached package. After an explicit preload of the published revision, the same deployment selected a new immutable plan for the changed encoder, with identical output and the same 936 MiB GPU and 1040 MiB host grants. The cloud check used each release's configured outside-pool reserve. The performance crossover used 224 MiB in every arm. [Installed file digests](installed-files.json) · [Boundary outputs](installed-audio.json.gz) · [Resolved release plans](installed-cloud.json.gz)

## Shared GPU with a long embedding batch

The eight starts below used a fixed request of 2,666 input tokens across eight embedding sequences, the same grouped Qwen package and the same decision model. The two package choices were the layer-two Whisper handoff and the BGE graph that computes only the final CLS projection above its 2,048-position threshold. All four fixed allocations, arrivals, the 42 ms scheduling slice and the running controller digest matched. The verifier compares the full model plan revisions in each cell. An earlier batch also changed the generation package in its combined arm and is excluded.

| Package changes | Speech P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 64.99 | 407.85 | 28.24 | 22.85 | 338.71 |
| BGE only | 61.57 | 405.76 | 27.55 | 24.37 | 338.81 |
| Whisper only | 67.20 | 410.14 | 28.38 | 26.55 | 337.18 |
| Whisper and BGE | 64.88 | 408.97 | 26.57 | 23.93 | 339.32 |

Each cell has two starts and twelve requests per role. The nearest-rank P95 is the largest of those twelve observations. All transcripts, decisions and generated tokens matched their controls. Maximum absolute embedding difference across cells was 1.04e-07. [Crossover summary](heavy-summary.json) · [All eight starts](heavy-starts.json.gz) · [Plan and fidelity checks](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/mixed/encoder-handoff/ingress-replay/verify_profiles.py)
