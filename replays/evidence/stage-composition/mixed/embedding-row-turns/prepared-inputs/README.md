# Preparing encoder inputs and yielding before the first GPU graph

The BGE release uses a private tokenizer to produce CPU token IDs, type IDs and attention masks for its long-row path. It preserves checkpoint normalization, special tokens, padding and context checks. The tokenizer declares that its consumer must select the encoder row-turn contract. The resolver checks this in the model plan. The worker binds the tokenizer once. A separate turn provider can yield after preparing inputs when the scheduler signals a waiting peer. At that point the session owns its CPU tensors and has charged zero texts and tokens. Both features are opt-in. The package retains its four-row CUDA graph, weights, 1824 MiB GPU grant and 1088 MiB host grant. [Package builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_package.py) · [Stage contract](../../../../../../docs/model-packages.md#stage-bindings)

## Isolated measurements

The original warm four-row session spent a median 1.78 ms in tokenization and token counting. One graph group took 3.50 ms including input transfer, device execution and the host result copy. The direct timing fixture was separate from the service comparison. [Intervals](direct-timing.json.gz)

The CPU-only crossover on the same eight texts used 64 measured calls per arm on CPUs 8–11. Reference and bound-provider median times were 1489 and 675 µs. Seven input groups were compared with both left and right padding. Empty strings, Unicode, literal special tokens and inputs beyond the encoder limit produced exactly the same three integer tensors. The service rejected over-limit text and accepted a subsequent request with the same ID. [Input tensors and timing](input-parity.json) · [Standalone SDK and service output hashes](entrypoints.json)

## Decision and embedding latency

The staggered replay placed decisions one to eight milliseconds after a long embedding request was acknowledged. Each arm covered 96 decision arrivals over two service starts, with eight vector and usage comparisons at each start. The four-model replay used the same audio, text, generation prompts, explicit priorities and memory grants as the previous controller qualification. Spellings of the new provider IDs appear in the recorded load receipts. [Staggered samples](staggered.json.gz) · [Four-model runs](final.json.gz)

| Workload and role | Control median / P95, ms | Release median / P95, ms |
|---|---:|---:|
| Staggered decision | 4.09 / 6.28 | 3.64 / 6.20 |
| Staggered embedding | 11.43 / 12.56 | 10.75 / 11.95 |
| Simultaneous decision | 3.02 / 14.43 | 6.76 / 12.03 |
| Simultaneous embedding | 18.36 / 22.09 | 17.35 / 24.30 |
| Simultaneous generation | 369.73 / 405.55 | 371.17 / 401.73 |
| Audio lag | 30.89 / 66.04 | 31.67 / 62.29 |

The simultaneous comparison has 12 observations per role and arm, so nearest-rank P95 equals the maximum. The selected arm yielded 5 times after input preparation. Its slowest decision waited 11.05 ms during generation/prefill_layers. All audio arrivals met the 120 ms target. Each role reproduced its control. The concurrent decision median and embedding P95 increased in this crossover. [Prior final release](../../../worker-pipe/terminal-forward/README.md) · [Summary](summary.json)

The eight-start component comparison tested the original row-turn release, the tokenizer alone, the handoff alone and both. The program ran those arms in forward and reverse order. The earlier handoff-only comparison and the complete traces are archived independently. [Component comparison](factorial.json.gz) · [Earlier handoff crossover](preliminary.json.gz)

## Interaction with a generator prefill boundary

All four starts kept the new embedding release and the same MTP draft. Two runs bound the existing two-layer prefill handoff and two bound the additional setup handoff. Both used identical fixed grants and outputs. [Paired traces](combined.json.gz)

| Generator provider | Decision median / P95, ms | Embedding median / P95, ms | Generation median / P95, ms | Worst audio lag, ms |
|---|---:|---:|---:|---:|
| layer | 3.43 / 8.77 | 16.25 / 19.63 | 369.46 / 403.42 | 61.08 |
| setup | 2.16 / 9.35 | 13.04 / 20.77 | 366.92 / 400.44 | 59.15 |

An additional generator handoff reduced median decision and embedding latency in this replay. Their P95 values increased. Both packages therefore expose their handoffs as deployment choices.

## Compatibility and independent workloads

Prepared-session cancellation and alternating sessions verified vector order, row and token accounting and graph output ownership. Explicit unload and EOF both exited cleanly. The installed package retained its file digests and returned identical results through the SDK and the shared service. [Session replay](interleaved.json) · [Retirement](retirement.json) · [Installed release](installed.json)

A cold start fetched the installed release from a loopback HTTP index. The next start saw an update with an unbound required encoder slot. The resolver read the index, reused the previous compatible release and returned the same vector with the same stage bindings and grant. [HTTP requests and activation receipts](cloud.json)

The fixed-grant replacement test exercised a late reply with a reused logical ID. The physical Intel NPU classifier produced identical SDK and service results with a median of 1648.1 µs over 301 calls. The Omni Thinker reproduced the archived image, audio and combined text outputs. The image denoiser matched the direct image digest on all 160 isolated or interleaved outputs. The pruned INT8 4B package reproduced its archived generation and top-128 distributions. [Activation replacement](replacement.json) · [Intel NPU](npu.json) · [Omni](omni.json.gz) · [DDIM](images.json.gz) · [Pruned 4B](pruned-int8.json.gz)

Frozen language panels use their original packages, worker CPU affinity, grants, stop policies and output limits. Rates pool tokens and seconds. The historical peak includes the previous release and all comparison starts retained by the preceding qualification. [Prior rates](../../../worker-pipe/terminal-forward/summary.json)

| Panel | Matched requests | Decode tok/s | Request tok/s | Decode vs peak | Request vs peak |
|---|---:|---:|---:|---:|---:|
| [08b-long](language/08b-long-receipt.json) | 128 | 359.76 | 344.97 | -0.083% | -0.108% |
| [08b-short](language/08b-short-receipt.json) | 48 | 365.65 | 330.47 | -0.173% | -0.288% |
| [4b-long](language/4b-long-receipt.json) | 64 | 123.88 | 118.80 | -0.160% | -0.145% |
| [4b-short](language/4b-short-receipt.json) | 42 | 248.34 | 217.84 | -0.174% | -0.072% |
| [8b-long](language/8b-long-receipt.json) | 64 | 111.47 | 98.57 | -0.130% | -0.117% |
| [8b-short](language/8b-short-receipt.json) | 42 | 215.61 | 186.64 | -0.200% | -0.236% |

## Reproduction

Build the release with the embedding package builder using the reference package, its CLS-capable model implementation, and `--shape 4 32 --cls-min-positions 2048 --row-shape 4 352 --ids-only --yield-after-prepare`. The input replay uses `replays/benchmarks/decoder_contention/long_embedding_input.json`. Run the staggered benchmark with `--repeats 6`. For the simultaneous replay, use `--coincident-arrivals --step-slice-ms 42 --decision-priority 9 --response-target-ms 120 --profile mtp-draft-int4-w3 --asr-outside-pool-mib 384 --worker-cpus 0 1 2 3 4 5 6 7` and pass the same long input to `--embedding-input`. Enable the cooperative yield page and run each GPU start serially. [Staggered replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_arrivals.py) · [Four-model replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) · [Input parity and CPU timing](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/embedding_input_parity.py)
