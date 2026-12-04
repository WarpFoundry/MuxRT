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

The candidate reused the device argmax tensor as the next input after checking the token for EOS on the host. Both arms reproduced all 73 LibriSpeech utterances across two starts each with identical grants. Summed time across 146 requests rose from 5.815 to 6.026 seconds. Four-model speech P95 rose from 54.28 to 59.55 ms. The original speech package remains selected. [Isolated model change](device-token.patch) · [Corpus rows](device-token-corpus.json.gz) · [Mixed timings](device-token-summary.json) · [Mixed traces](device-token-starts.json.gz)

## Dispatch admission

When every matching queue is busy, the dispatcher can defer building its immutable memory views. Four pinned starts per binary with 16 resident models and 100,000 timed checks per start reduced the median busy poll from 486.55 to 192.03 ns. The same operation on an idle queue measured 33.61 versus 35.59 ns. Both binaries enforced the same model grants. [Raw polling measurements](admission-poll.json)

On two independent starts per arm, the four-model replay measured speech P95 at 59.46 versus 55.89 ms, generation at 399.78 versus 398.26 ms, embedding at 21.00 versus 14.70 ms and decision at 15.94 versus 14.91 ms. All 24 audio deadlines held across the two arms. Each P95 used 12 requests, so tail differences include run-to-run variation. [Binary digests, per-start rates and tail attribution](admission-summary.json) · [Raw requests](admission-starts.json.gz)
