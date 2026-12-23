# Verification rounds for Qwen3-8B FP8 DSpark

Two package profiles raise the maximum verification rounds per worker turn from 4 to 12. Each uses the same 48 release files as its four-round counterpart, including target and draft weights, operators and decoder implementation. The short and long panels retain their respective verification trees. The only manifest change within each pair is `speculative_decoding.options.rounds_per_step`. The controller binary SHA-256 was `2296259e34f24757585d6dfc64c09e28fbd28a9cfb02f005dad8de69ba303a8e`.

| Frozen panel | Timed responses across two starts | Previous best decode / request tok/s | Twelve rounds, pooled decode / request tok/s |
|---|---:|---:|---:|
| Up to 64 tokens | 84 | 210.715 / 183.004 | 211.170 / 183.268 |
| Up to 256 tokens | 128 | 106.625 / 94.775 | 106.944 / 95.022 |

Both starts cleared both prior highs on each panel. Inputs and complete output IDs matched for all 212 responses. Historical highs include the prior full suites and matched single-panel runs. The four-round rates in the summary come from the archived combined suite. These measurements qualify two package profiles independently. [Per-start results](summary.json) · [Short manifest](short-manifest.json) · [Long manifest](long-manifest.json)

A separate long-panel experiment cancelled a running 256-token generation and immediately submitted an eight-token request. Two starts per arm ran in 4, 12, 12, 4 order with 16 cancellations per arm. Each worker had CPUs 0 through 7, a 15,360 MiB fixed GPU grant and a 2,048 MiB host grant. All foreground tokens and fixed grants matched. P95 from cancellation acknowledgement to the next completed response was 207.94 ms for both arms. P95 time to the terminal cancellation receipt increased from 49.65 to 50.12 ms. The sample size limits interpretation of sub-millisecond differences. [Request and cancellation receipts](cancel.json.gz)

Use the [frozen panel runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) with the references under `replays/evidence/speculative-decode/qwen3-8b`, stop IDs 151645 and 151643 and worker CPUs 0 through 7. For the cancellation comparison use the [cancellation runner](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/cancelled_generation.py) with both long deployments, the same service executable in both positions, `--task spec-generate --stop-id 151645 --stop-id 151643 --offset-ms 45 60 90 120`.
