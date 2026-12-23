# Fixed grants and worker activation

The machine controller accounts for physical memory shared by resident workers. A successful admission now reads the ledger directly. Over-capacity diagnostics still identify every affected domain. The instance worker owns model replacement and refuses a new load while it holds live sessions. A cancelled or completed session releases its slot. The package keeps its own stage bindings and tensor layouts. [Layer ownership](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/docs/repository-layout.md#execution-layers)

## Control-path cost

With 16 resident models, the median cost to submit, select and complete a warm request fell from 1.906 to 1.712 µs (10.19%). Four samples per binary used 100,000 requests each, Linux CPU 12 and the order A-B-B-A-A-B-B-A. The separate service test used 16 catalog entries and one live worker. Its per-start median request latencies were 0.426 and 0.439 ms for the control, and 0.424 and 0.433 ms for the candidate. The service samples include IPC. [CPU samples](scheduler.json) · [Service samples](service-ticks.json.gz)

## Six language panels

The control was built at `b6daa1d`. Each candidate and control pair used the same model revision, device, stage bindings, fixed grant and request policy. Candidate worker affinity was read from Linux and verified as CPUs 0–7. All 388 sequences in each arm matched the frozen references token for token. Rates pool tokens and time across each panel. Decode timing starts after the first token. Whole-request timing includes input processing. Historical highs use all eligible records in the repository at `b6daa1d`; each rate can have its own best run.

| Panel | Requests | Decode control / candidate (tok/s) | Whole request control / candidate (tok/s) | Decode vs prior high | Whole request vs prior high |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 366.78 / 366.70 | 351.41 / 351.47 | -0.100% | -0.084% |
| 08b-short | 48 | 372.45 / 372.75 | 335.48 / 336.46 | +0.005% | -0.037% |
| 4b-long | 64 | 123.62 / 124.70 | 118.57 / 119.55 | +0.050% | +0.028% |
| 4b-short | 42 | 249.77 / 250.06 | 218.93 / 219.32 | +0.052% | +0.084% |
| 8b-long | 64 | 111.61 / 112.23 | 104.81 / 105.37 | -0.006% | -0.014% |
| 8b-short | 42 | 217.21 / 217.14 | 188.05 / 187.92 | -0.091% | -0.099% |

The candidate reached 5 of 12 historical highs. The archived 8B short experiment uses a fixed tile of 128. A separate replay of the shipping release with its own rank-stage binding measured 216.11 decode and 187.14 whole-request tok/s. The short experimental result and the shipping result have different release identities. [Historical sources](historical-language.json) · [Paired timings](language-comparison.json) · [Control traces](control) · [Candidate traces](language) · [Shipping receipt](shipping-8b-short-receipt.json)

## Four models on one GPU

Generation, speech recognition, embedding and decision inference shared fixed grants. Eight runs across four controller builds reproduced the reference outputs and cancellations at the same arrival times and worker affinities. The final two runs reached zero of the five individual records from 54 previous starts. The historical best column draws from multiple starts.

| Metric | Control starts | Candidate starts | Historical best |
| --- | ---: | ---: | ---: |
| Speech P95 (ms) | 37.11 / 35.23 | 36.90 / 37.28 | 31.01 |
| Generation P95 (ms) | 371.77 / 371.39 | 372.78 / 371.89 | 367.23 |
| Embedding P95 (ms) | 12.29 / 13.89 | 9.94 / 14.89 | 7.29 |
| Decision P95 (ms) | 9.75 / 11.86 | 10.06 / 13.59 | 5.61 |
| Active generation (tok/s) | 360.68 / 360.53 | 361.18 / 360.36 | 364.80 |

[Per-start comparisons](mixed-comparison.json) · [Raw mixed runs](mixed.json.gz)

## Workload and device checks

- Two Whisper implementations reproduced all 73 frozen utterances on each of two starts. The graph provider recorded medians of 22.80 and 22.46 ms. The previous best was 22.20 ms. [Corpus results](corpus-comparison.json) · [Raw speech runs](corpus.json.gz)
- The opaque pruned INT8 4B release matched six chat responses and a top-128 next-token response. The warm median was 319.1 ms against a recorded 323.3 ms. [Pruned release results](pruned.json)
- The Omni worker served text, audio and image stages and overlapping image and audio requests. The CUDA diffusion worker reproduced reference image hashes under fixed grants. The external Intel NPU denoiser produced the same latent through the offline SDK and shared service with hardware activity recorded. [Omni](omni.json.gz) · [CUDA diffusion](diffusion.json.gz) · [NPU graph](grouped-npu.json)
- Killing a CUDA worker closed the old connection. A fresh worker accepted the same request identifier, produced the replacement output and released its grant on stop. A separate regression attempts to reload weights with two live sessions and checks the original outputs. [Device receipts](grouped-replacement.json) · [Session regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/task_runner.py)

## Reproduction

Run the controller microbenchmark from the repository root with `cargo bench --locked --offline -p dispatch --bench fixed_grants`. For a language replay, use an installed matching release, its worker dependencies and the corresponding frozen input. For example, with the packed-snapshot 0.8B long deployment available in `$DEPLOYMENT`:

```sh
python3 -m replays.benchmarks.stage_composition.panel "$DEPLOYMENT" \
  replays/evidence/stage-composition/whole-release/reference-08b-long.jsonl.gz \
  target/release/muxrt /tmp/08b-long.jsonl.gz \
  --match-activation replays/evidence/stage-composition/plugin-boundaries/fixed-domain-admission/language/08b-long-receipt.json \
  --receipt /tmp/08b-long-receipt.json --worker-cpus 0 1 2 3 4 5 6 7 \
  --tokens 256 --mtp --stop-id 248046
```
