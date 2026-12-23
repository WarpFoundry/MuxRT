# Installed stage providers on edge workers

Deployment selects the release and interpreter. Machine control resolves stage capabilities and fingerprints the selected installed code for profiling. Each activation resolves its provider handles once. The model owns stage order, intermediate buffers and yield points. A bare entrypoint continues to refer to a module in the release. A native worker declaring a Python result encoder now fails during cloud selection, matching the local catalog.

## Source selection and fixed grants

A package-owned BGE worker loaded its tokenizer preparation stage from an independently installed module with the same implementation as the release export. The site variant omitted the tokenizer provider file from its release. Speech, generation and decision workers shared its CUDA queue. Embedding vectors, their metadata, speech results, decisions and generated tokens matched across four service starts. Each model retained its fixed grant. The controller changed before the last source-selection start, so these traces establish compatibility and output equivalence. [Source-selection trials](embedding-routes.json.gz)

A managed Python package selected one installed projection and left an absent optional implementation unused. Its release ID and worker command stayed fixed across four CUDA starts. The first start measured one byte of live tensor storage, the second reused the measurement, the third measured the updated 64 MiB implementation and the fourth reused that measurement. All four replied with `[6]`. The service and offline SDK also exercised a lazily generated callable shared by two slots. A shadowing release file was rejected before its module body ran. On the physical Intel NPU, the existing compiled denoiser reproduced its guided output through both entry points. [CUDA memory receipts](profile.json) · [NPU receipts](npu.json) · [Service and SDK regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

## A borrowed CUDA graph output in Qwen prefill

An experimental 0.8B release exposes one extra stage slot. At activation the site plugin captures the package's input normalization for a declared shape. The first linear-attention layer reads the borrowed output before the next replay. Other shapes retain the existing layer implementation. Six interleaved inputs, including a same-shape peer, early stop and neighboring shapes, reproduced all 50 stored tensors per input and final tokens. The cancelled partial cursor was released. [State comparison](prefill-states.json.gz) · [Provider source](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/installed-stage-exports/isolated_unary_graph.py)

Separate instrumented host timestamps locate work between Python callbacks. The interval after convolution and before gated normalization includes recurrence, gate preparation and launch overhead. It cannot establish individual GPU kernel times. The timing table below uses the uninstrumented handoff harness, the same 93-token prompt and the same CUDA async allocator backend. Each value is the median of eight samples from request open to the first synchronized layer boundary. Each pair followed 1.6 seconds of idle time with immediate reuse. [Host timestamps](host-dispatch.json.gz) · [Handoff samples](first-turn.json.gz)

| Start | After idle (ms) | Immediate reuse (ms) |
| --- | ---: | ---: |
| old-1 | 4.917 | 1.809 |
| norm-1 | 5.686 | 1.820 |
| norm-2 | 3.303 | 1.497 |
| old-2 | 6.358 | 1.820 |

The service ran the baseline and captured releases on 48 frozen prompts each. Both reproduced every reference sequence and retained a 5,258 MiB device grant. Each isolated arm has one service start. Three of the 48 prompts have the 93-token captured shape, so the aggregate difference cannot establish a general throughput gain. [Isolated service comparison](interactive-summary.json)

| Prefill provider | Decode tok/s | End-to-end tok/s |
| --- | ---: | ---: |
| base | 372.11 | 335.71 |
| capture | 372.77 | 336.71 |

The final controller also ran baseline, capture, capture and baseline with the same installed BGE provider. Each start used six coincident arrivals per role, the same affinity, fixed grants and 42 ms turn budget. The twelve samples per role and arm make P95 the slowest recorded arrival. All outputs matched. [Service traces](mixed.json.gz) · [Queue timing](mixed-summary.json)

| Prefill provider | Generation active tok/s | ASR P95 ms | Generation P95 ms | Embedding P95 ms | Decision P95 ms | Audio deadline misses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| base | 360.84 | 35.79 | 372.08 | 14.84 | 11.90 | 0 |
| capture | 362.67 | 36.09 | 370.20 | 13.92 | 12.85 | 0 |

The capture improved pooled generation rate and embedding latency in this replay, while speech and decision P95 increased. The direction of the after-idle first-turn change also differed between the two paired starts. The capture remains a qualification fixture. Its first contention start reached 0 of five previous bests across 232 workload-matched starts. Existing deployment defaults retain their qualified providers. [Historical comparison](mixed-history.json)

## Frozen language panels

Across six standard deployments the final controller reproduced 388 reference sequences. It reached 0 of 12 historical throughput highs. Each comparison requires matching the original release, bindings, device and request policy. The new experimental prefill slot is measured separately above. [Historical throughput and paired timing](language-report.json) · [Run receipts](language)

## Reproduction

Use the previously qualified interactive position-table Qwen and numeric-JSON BGE releases. Apply the provided manifest and code deltas to independent copies. For BGE, place the original `worker/embedding_row_inputs.py` on the worker interpreter's module path as `bge_site_inputs.py` and omit the original file from the site release. Install `isolated_unary_graph.py` on the same interpreter's path for the experimental Qwen release. [Qwen delta](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/installed-stage-exports/prefill.patch.gz) · [BGE delta](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/installed-stage-exports/embedding.patch.gz)

Run the direct prefill harnesses with `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync`. Use `composed_prefill_states --urgent-layer-handoff --neighbor-lengths` and `prefill_first_turn --idle-ms 1600 --repeats 8` on the 0.8B official MTP reference. Use `prefill_host_segments` for instrumented dispatch times. For mixed service replay, enable cooperative yielding, select the package default, coincident arrivals, a 42 ms slice, 120 ms response target, release-declared speech headroom and worker CPUs 0 through 7. Run GPU trials serially. Repeat memory calibration using `python3 -m replays.runtime.installed_stage_profile WORKER MUXRT profile.json --stage-export`. The measured final controller SHA-256 was `8beeac7b3c2a42b5a4bc853edfdc47d1ff4ce9dc64f7cfe621e20eddc294f1f6`. [Prefill harnesses](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/prefill_first_turn.py) · [Host sampling](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/prefill_host_segments.py) · [Mixed replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py)

The final source passed 187 Rust workspace tests, 20 tests in the minimal muxrt build and 20 focused Python activation, identity and plugin tests. The local stage-placement and cloud release-index integration programs also passed.
