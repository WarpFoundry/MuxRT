# Worker activation and plugin ownership

The generic Python worker resolves the model, stage exports and runner adapters before constructing the model. During activation a single owner confirms the selected stage bindings and validates the final runner. Package-owned workers can use the same release namespace through `stage_loader`. The service and offline SDK test loads a worker three directories below the release root. An invalid selected export fails before the fixture allocates its model. A legacy worker can provide its release directory explicitly. [Public contract](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/model-packages.md#python-stage-implementations) · [Both entry points](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

## Four tasks on one GPU

Two independent starts per speech provider used Qwen3.5-0.8B generation, Whisper transcription, BGE embedding and a decision request on the same RTX 5060 Ti. The two speech releases use the same weights and decoder. Both can yield between encoder graphs. The optional implementation can also yield before the first graph when a foreground request is waiting. BGE bound its tokenizer through the same SDK. A fifth start repeated the standard provider after the memory-profile identity change. All five runs matched isolated peer outputs and one-shot ASR tokens, handled cancellation and retained the fixed grants. [Raw service replays](mixed.json.gz) · [Comparison with 49 previously archived matched starts](comparison.json)

| Encoder and start | ASR P95, ms | Generation P95, ms | Embedding P95, ms | Decision P95, ms | Active generation, tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard, first | 31.34 | 367.23 | 10.07 | 10.56 | 364.37 |
| Optional early yield, first | 40.10 | 372.94 | 13.97 | 14.28 | 361.55 |
| Optional early yield, second | 31.01 | 367.38 | 7.52 | 6.99 | 364.77 |
| Standard, second | 32.82 | 368.17 | 9.29 | 9.51 | 362.39 |
| Standard, final profile-aware build | 33.14 | 368.25 | 14.80 | 15.08 | 361.43 |
| Previous best per metric | 31.27 | 367.39 | 7.29 | 5.61 | 364.80 |

The reference row combines the historical best of each column. No individual start reached all five. The range of the optional provider across its two starts supports keeping it opt-in. In a separate forced-yield test, each resumed session produced 4,608,000 cross-attention cache values equal to eager execution. The optional provider also allowed cancellation before the first graph and between graphs. [Session and storage receipts](encoder-states.json)

## Diffusion and device plugins

The GPU image denoiser ran 38 standalone cases and two overlapping cases at each of four starts. All images matched the reference hashes. A forward-only graph and a complete prepared denoising step each reserved 1,668 MiB on the GPU. On the 32 single-step cases, client medians were 5.10 and 5.21 ms for the forward graph, and 4.53 and 4.52 ms for the complete step. These measure the two provider implementations on the current runtime. [Images, timing and fixed grants](image.json.gz)

On Intel AI Boost the built-in NPU queue and an external provider each loaded the same three compiled graphs. Both returned the same latent with a 145 MiB host reservation and 367,476 bytes of confirmed physical backing. The external queue also ran from the offline SDK. All three runs advanced the device's busy counter. The test restored the original device ACL. [NPU service and SDK receipts](npu.json)

## Memory-profile identity

Four starts used the same projection release, worker path, adapter and user configuration. A private copy of the engine loader supplied a one-byte allocation for the first two starts and a 64 MiB allocation for the last two. The test held the loader file size and timestamp constant while replacing its contents. The first start measured each variant and the next reused its measurement. Both variants returned the same output. [Memory-profile keys and observed tensor storage](sdk-profile.json) · [Regression fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/runtime/installed_stage_profile.py)

## Language and multimodal packages

Six frozen generation panels used the installed 0.8B MTP, 4B XPress and 8B DSpark deployments on one GPU. Every generated token matched in all 388 requests. Each row is one service start with batch one and CPU affinity 0–7. Prior bests are selected by the archive comparator across qualifying providers on the same workload. The percentage differences include provider choice and run-to-run variation. [Policy, archive matches and rates](language-report.json) · [Per-request traces and startup receipts](language)

| Panel | Decode, tok/s | Whole request, tok/s | Decode vs prior best | Whole request vs prior best |
| --- | ---: | ---: | ---: | ---: |
| 08b-long | 362.00 | 347.19 | -1.380% | -1.301% |
| 08b-short | 372.72 | 336.49 | -0.003% | -0.027% |
| 4b-long | 124.23 | 119.14 | -0.324% | -0.313% |
| 4b-short | 249.15 | 218.63 | -0.311% | -0.230% |
| 8b-long | 111.91 | 105.09 | -0.290% | -0.275% |
| 8b-short | 216.24 | 187.25 | -0.505% | -0.460% |

The 3B Omni Thinker bound audio, vision and text stages in one worker. Image-only, audio-only and combined requests matched the reference. The image and audio sessions also matched when interleaved. The package retained an 11,968 MiB GPU grant. [Selections and outputs](omni.json.gz)
