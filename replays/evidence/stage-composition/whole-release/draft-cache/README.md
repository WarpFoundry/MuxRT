# Private full-attention draft KV on a fixed CUDA grant

The final Qwen3-4B XPress comparison used the same MuxRT controller, decoder implementation, target, draft, verification widths, model operators and freeze files. The candidate selected `draft_cache: dense_buffer`; the control used the default dynamic cache. Each arm started one service per panel on an RTX 5060 Ti, with batch one, four warmups, worker CPUs 0–7 and the same EOS IDs. The 64 long and 42 short request inputs and output IDs matched exactly. Verification steps, proposed tokens and accepted tokens matched for every individual request. Each single-session profile held a fixed GPU reservation of 12,928 MiB. Cancellation used two starts and 16 arrivals per arm per length. Replacement time includes completion of the eight-token foreground request.

| Panel | Exact requests per arm | Verification rounds | Proposed / accepted | Decode tok/s, control → candidate | Request tok/s, control → candidate | Replacement P95, control → candidate |
|---|---:|---:|---:|---:|---:|---:|
| long | 64 | 2,338 | 34,980 / 6,296 | 117.642 → 117.919 | 113.051 → 113.315 | 102.76 → 102.80 ms |
| short | 42 | 372 | 5,535 / 2,304 | 242.509 → 242.599 | 213.130 → 213.257 | 92.94 → 92.37 ms |

One model-worker run per throughput arm limits conclusions about small rate differences. The earlier two-start crossover and its cancellation tails are archived under [prototype](prototype/README.md). The shipped candidate checks the declared context before opening the target and exercises the maximum draft allocation in its startup probe. [Long timings](long/summary.json) · [Short timings](short/summary.json)

In a separate two-session service run the 704-token plan allocated 720 positions per draft KV bank (14,745,600 bytes in total per session). The process held a GPU reservation of 13,184 MiB for two sessions. Independent 256-token responses matched both frozen references, with interleaved dispatches on a 25 ms scheduler budget. An oversized request received a plan input mismatch, a subsequent valid request completed, and the allocator ledger released the grant on shutdown. [Load receipt, per-request intervals and release](sessions.json)

To reproduce the paired panel, start with the qualified XPress package and the archived candidate manifest for each panel. Use the f40c767 adapter in both arms and omit the candidate's draft cache option for the control. Run the public service panel with `--record-slices` and the 64/256-token limits, then run the cancellation replay at arrival offsets 45/60/90/120 ms. Recalculate both summaries with `replays.benchmarks.stage_composition.turn_comparison --match-verification` and the reference from the [preceding suite](../short-turns/suite/). The `draft_cache_sessions` benchmark repeats the two-session qualification using the long deployment and its frozen 4B reference.

### Six-panel replay with the existing 8B release

The controller with executable identity tracking ran both buffered XPress packages, the extended MTP package and the two previously qualified DSpark releases. All 388 outputs matched. Nine rates met or exceeded the preceding complete-suite highs. When the comparison also includes matched independent runs, including this round of XPress and DSpark experiments, two of twelve rates reached their maximum. Both were on 4B long, with 117.970 decode tok/s and 113.368 request tok/s. [Complete-suite rates](suite/suites.json) · [Matched individual and suite highs](suite/all-matched.json)
