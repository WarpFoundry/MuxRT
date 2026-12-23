# Qwen3-4B XPress verification turn length

The 256-token panel used 32 frozen prompts repeated twice per service start on the RTX 5060 Ti. The archived package ran first on the current controller. Two package copies then used the same MuxRT DFlash adapter with live arrival hints, model weights, target verifier, draft width, stop IDs, grants and worker affinity. Their manifests differed only in the maximum verification rounds per turn. The crossover order was 12, 4, 4, 12. Every one of the 320 responses exactly reproduced its frozen token sequence.

| Profile | Starts | Decode tok/s | Whole-request tok/s |
|---|---:|---:|---:|
| Previous recorded high per metric | — | 117.32 | 112.77 |
| Archived package on this controller | 1 | 117.36 | 112.80 |
| Current adapter, 4 rounds | 2 | 117.16 | 112.62 |
| Current adapter, 12 rounds | 2 | 117.71 | 113.14 |

Rates pool the timed tokens and seconds. Both 12-round starts exceeded the historical highs on both clocks. The speedup over the four-round contemporary control was 0.47% for decode and 0.46% for whole requests. The archived package also exceeded both highs in its single start.

In the separate same-device test a foreground decision arrived 85 ms into a 160-token generation. Under a 42 ms scheduler budget both current profiles used 14 generation dispatches in every trial. Across ten trials per profile median decision wait was 17.45 / 17.42 ms and median generation time was 484.54 / 485.02 ms for 4 / 12 rounds. This contention panel uses the long release with the shared arrival prompt. Its scope differs from the original short-release contention result.

To repeat, let two copies of the long XPress release use the installed checkout's `src/plugins/decoding/dflash_block.py` as their packaged decoder. Set `speculative_decoding.options.rounds_per_step` on the selected target to 4 and 12 respectively. Run the [frozen panel](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) with the Qwen3-4B long `muxrt_xpress` reference, 256 tokens, stop IDs 151645 and 151643 and worker CPUs 0 through 7. The [contention replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/replay.py) uses the same packages with cooperative hints enabled. [Summary and binary digest](summary.json) · [Raw contention trials](contention.json.gz)

The [qualified twelve-round manifest](muxrt_model.json) can be placed alongside a copy of the matching target and draft release files and the recorded decoder implementation. The [qualification summary](summary.json) identifies both file digests.
