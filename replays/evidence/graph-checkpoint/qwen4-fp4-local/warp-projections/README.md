# Screening exact-output prefill changes

Both experimental projection schedules increased the median first-step time at every measured prompt length. Neither ships. On an RTX 5060 Ti, the same 90 requests produced an identical SHA-256 for all three streams of 1,080 × 248,320 FP32 logits. The original checkpoint passed verification before and after the trials.

| Build | Repeated 16 / 128 / 512 (ms) | Changing 16 / 128 / 512 (ms) | Development (ms) |
| --- | --- | --- | --- |
| 1541d312 | 32.41 / 149.87 / 614.34 | 60.97 / 205.44 / 633.25 | 496.26 |
| warp, four channels | 34.31 / 156.90 / 640.16 | 64.08 / 210.11 / 667.10 | 496.97 |
| half, two channels | 33.96 / 159.55 / 650.49 | 63.56 / 216.45 / 669.56 | 503.82 |

The patches assign eight input rows per warp and vectorize aligned joint projections while preserving reduction order. Each binary ran once in table order. The repeated panel drops two warmups per length. The changing panel measures the last request per length in each of five rounds. The development median covers 24 single-output prompts. Raw output includes device readback and pipe overhead. These diagnostics cannot establish service TTFT, quality parity or a Flare speed comparison.

Run from this directory with absolute input paths and a full Git checkout.

- `bash probe.sh` checks the archived source patches, recorded byte counts and hashes against the previous control, then recomputes medians from logs. Recomputing the actual logits requires a GPU.
- `bash probe.sh MODEL LAYOUT QUESTIONS` rebuilds all three binaries with CUDA_HOME and replays the pinned panel.
- `bash probe.sh MODEL LAYOUT QUESTIONS BINARY` screens another compatible stream executable with the same execution plan. A mismatch fails before timing is reported. The byte counter and digest consume the stream without writing a GiB per trial to disk.

The binary hashes identify the original local builds. Rebuilds are checked by output because compiler versions can change executable bytes.
