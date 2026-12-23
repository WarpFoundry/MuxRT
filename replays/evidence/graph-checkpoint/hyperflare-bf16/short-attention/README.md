# Short prefill attention on 24 December 2026

We tested whether using the same batched attention path for short and
long prompts would recover first-token losses. Lowering the minimum
window from 256 to 16 rows changed 24 choices across 1,536 prompts.
It did not recover either 11074 or 11095. We rejected this change
before timing it. No production dispatch changed.

| Qwen3.5 | Panel | Current correct | Short matrix correct | Newly lost | Gained | Misses vs fresh Hyperflare |
|---|---|---:|---:|---:|---:|---:|
| 2B | Development | 136 | 133 | 4 | 1 | 3 |
| 2B | Holdout | 144 | 146 | 0 | 2 | 1 |
| 4B | Development | 190 | 189 | 1 | 0 | 2 |
| 4B | Holdout | 201 | 201 | 1 | 1 | 0 |

The [results](results.jsonl) use one forward order per policy. Each
control reproduced every first token and log probability of the
[frozen installation](../fresh-panels-5ea78f6a/). Either order of
either recorded adjacent Hyperflare process counts for the last column.
The controls and probe used the same single-session BF16 settings, RTX
5060 Ti and 1,024-token context. The isolated worker applied the original
graph rounding and prefill policies to direct loads. The only difference
between runs was eligibility for batched attention.

## Replay

Run `bash recheck.sh | diff - results.jsonl` with pipefail enabled.
For new captures apply probe.patch with git apply in a disposable MuxRT
58dbc018 tree. Build extensions/hybrid-cuda with CUDA 13, cuBLAS and
MUXRT_HYBRID_ARCH=sm_120. Check the worker digest with
`sha256sum --check worker.sha256 < PATH_TO_WORKER`. Replace both
hybrid and gated-blocks workers in an isolated 5ea78f6a runtime.
Run `bash compare.sh HOST MODELS_ROOT PANELS_DIR HYPERFLARE_BF16_DIR NEW_DIR`
with [both input panels](../../../../benchmarks/decoder_panel/questions/).
Only the probe recognizes the environment switches in that script.
