# Safe points under four-model GPU contention

The RTX 5060 Ti served six coincident arrivals per role per start. Generation, Whisper speech, BGE embedding and the decision probe kept their private grants. All arms used a 42 ms slice and a 120 ms audio target. Each comparison below has two fresh service starts per arm. Every audio deadline held and each arm reproduced the reference outputs within the existing embedding tolerance. Nearest-rank P95 is the maximum of 12 observations per role. The raw traces retain submission times and attribution for the actual tail request.

## Package turn lengths

| Generation check interval / maximum speech tokens per turn | Speech P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2 layers / 4 tokens | 56.08 | 396.34 | 17.57 | 18.45 | 348.30 |
| 1 layer / 4 tokens | 55.01 | 403.94 | 17.20 | 16.06 | 349.08 |
| 2 layers / 8 tokens | 53.98 | 401.07 | 18.16 | 18.38 | 348.44 |
| 1 layer / 8 tokens | 54.02 | 399.47 | 17.70 | 13.78 | 348.61 |

The two manifest changes are independent. The generator checked its existing yield hint after the selected number of layers. The speech decoder checked its hint after each token, up to the selected cap. Eight starts ran in symmetric order. [Start order, tail attribution and bindings](turn-limits-summary.json) · [Request traces](turn-limits-starts.json.gz)

## Prefill setup boundary

An opt-in model stage can yield once after embeddings, positions and the private cache are ready, before running the first decoder layer. Resumption starts at layer zero. Five real-weight cases each matched all 50 hidden or cache tensors and all generated IDs, including one-token, 512-token and chat inputs. Cancelling after setup released the saved hidden tensor. [Forced yields, release checks and solo timings](setup-fidelity.json)

The initial crossover reduced decision P95 from 17.75 to 11.96 ms. Its independently bound repeat measured 12.46 ms for ordinary layer checks and 13.72 ms for the additional setup boundary. Speech P95 rose from 54.27 to 56.43 ms in the repeat. The ordinary layer provider remains the configured production choice. To exercise this option use the prefill package builder with `--yield-after-setup`. Supply the same flag to its real-weight fidelity replay. [Initial crossover](setup-summary.json) · [Declared provider crossover](bound-setup-summary.json) · [Initial starts](setup-starts.json.gz) · [Bound starts](bound-setup-starts.json.gz)

## Speech token handoff

The candidate reused the device argmax tensor as the next input after checking the token for EOS on the host. Both arms reproduced all 73 LibriSpeech utterances across two starts each with identical grants. Summed time across 146 requests rose from 5.815 to 6.026 seconds. Four-model speech P95 rose from 54.28 to 59.55 ms. The original speech package remains selected. [Isolated model change](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/mixed/foreground-safe-points/device-token.patch) · [Corpus rows](device-token-corpus.json.gz) · [Mixed timings](device-token-summary.json) · [Mixed traces](device-token-starts.json.gz)

## Dispatch admission

When every matching queue is busy, the dispatcher can defer building its immutable memory views. Four pinned starts per binary with 16 resident models and 100,000 timed checks per start reduced the median busy poll from 486.55 to 192.03 ns. The same operation on an idle queue measured 33.61 versus 35.59 ns. Both binaries enforced the same model grants. [Raw polling measurements](admission-poll.json)

On two independent starts per arm, the four-model replay measured speech P95 at 59.46 versus 55.89 ms, generation at 399.78 versus 398.26 ms, embedding at 21.00 versus 14.70 ms and decision at 15.94 versus 14.91 ms. All 24 audio deadlines held across the two arms. Each P95 used 12 requests, so tail differences include run-to-run variation. [Binary digests, per-start rates and tail attribution](admission-summary.json) · [Raw requests](admission-starts.json.gz)

## Embedding provider and model-private work

A pooled BERT embedding uses only the final CLS output. Its last layer can compute a single query and feed-forward row while retaining every key and value. The reference model package offers this implementation in model-packages commit `02ce370`. The MuxRT fixture binds it as `embedding.cuda.cls-graph` with `--cls-min-positions 2048`. The threshold counts padded tokens across the batch. It applies to this release, device and deployment envelope. The scheduler sees one embedding request in both cases.

The final opt-in package and the full projection had identical vector and usage hashes for all 12 fidelity cases below the threshold. The other three differed by at most 1.50e-7 per coordinate with identical token usage. Both held 1824 MiB of GPU and 1088 MiB of CPU memory. At 8 × 512 positions median service round-trip fell from 19.040 to 16.155 ms, at 4 × 512 from 11.322 to 9.516 ms and at 8 × 256 from 11.303 to 9.940 ms. At 8 × 255 the unchanged path measured 11.245 versus 11.183 ms. The 92-token request measured 2.485 versus 2.602 ms. Each statistic pools 80 calls from two starts. [Output fidelity](embedding-fidelity.json) · [All shape timings](embedding-shapes-summary.json) · [Timed requests, including the unconditional prototype](embedding-shapes.json.gz)

With eight natural-language inputs padded to 344 positions, four-model P95 changed from 74.14 to 66.41 ms for speech, 421.09 to 409.28 ms for generation and 32.95 to 31.47 ms for embedding. Decision P95 rose from 28.82 to 31.40 ms. The largest embedding difference was 1.05e-7. Other outputs matched and all audio deadlines held. The ordinary four-model fixture remains distinct from this heavier input. [Frozen request](../../../../benchmarks/decoder_contention/long_embedding_input.json) · [Long-input comparison](long-embedding-summary.json) · [Long-input traces](long-embedding-starts.json.gz) · [Short-input unconditional prototype](embedding-cls-summary.json) · [Short-input prototype traces](embedding-cls-starts.json.gz)
## Whole-service checks

The same release controller also ran image diffusion and a multimodal Thinker. Four diffusion starts reproduced all 152 solo and eight interleaved images against the direct checkpoint at each seed. Of the 32 distinct untraced one-step requests per start, the full DDIM step graph took a median 5.00 ms versus 5.30 ms for the UNet graph. Both arms returned the same images. [Diffusion and Omni timings](diffusion-omni-summary.json) · [Diffusion requests](diffusion-starts.json.gz)

The Thinker bound separate vision, audio and text implementations in one worker. With a 42 ms slice, its grouped text turn reproduced the image, audio and combined tokens, including interleaved image and audio requests. In four paired repetitions, median end-to-end latency was 203.02, 422.07 and 317.96 ms respectively, compared with 202.96, 420.87 and 317.14 ms through the checkpoint's reference path on that worker. [Omni inputs, phase traces and timings](omni-start.json.gz)

Four alternating physical NPU service starts preserved label 3, SDK/service agreement, device assignment, worker digest and the 113 MiB shared-memory grant. After 64 warm-ups, 602 timed calls per controller gave median/P95 of 1340/1856 µs before and 1525/2081 µs after the admission change. This panel regressed on both pooled metrics. [NPU comparison](npu-summary.json) · [Per-call latency and device receipts](npu-starts.json.gz)

Six public-service language panels reproduced all 388 generated sequences at matched inputs, stopping policies, package revisions and grants. All 12 throughput values exceeded the historical thresholds frozen before the prior grouped-query work. Only one reached the immediately preceding release replay and zero reached the highest recorded like-for-like measurement including exploratory runs. The cross-domain performance gate remains open. [Per-panel rates against all three baselines](generation-summary.json) · [Frozen release traces and receipts](generation)

The installed CLS package was rebuilt independently from the reference release. All 15 declared files matched the qualification package. A fresh service start with the release binary matched its plan identity, provider binding, grant and all nine workload hashes. [Installed release check](embedding-installed.json)
