# Group masked queries during target verification

On the RTX 5060 Ti, the 4B XPress target previously expanded each KV head into four copies before masked scaled dot-product attention. The new package folds the query group into the query-row dimension, reuses each original KV head and repeats the visibility mask in the corresponding row order. Unmasked prefill retains its existing attention backend. The release binds the implementation to its own attention modules at load. The scheduler, worker protocol, model weights and fixed grants are identical to the control.

| Qwen3-4B workload | Prior service decode / request tok/s | Screening package | Installed release |
|---|---:|---:|---:|
| Short, 42 requests | 242.881 / 213.618 | 247.926 / 217.507 | 248.536 / 217.994 |
| Long, 64 requests | 117.931 / 113.358 | 123.808 / 118.719 | 124.020 / 118.937 |

Each cell represents one independent service start, batch one and four warmups. The candidate rows matched all frozen token IDs and retained the original per-workload stop policy, CPU affinity, controller digest and fixed memory grants. The release improved decode throughput by 2.33% on short requests and 5.16% on long requests against the preceding shipped controller and package. The screen and release ran sequentially. These observations do not estimate run-to-run variance.

The optional operator lives in AxonMill commit `fc6b930` in `axonmill/runtime/masked_query_groups.py`. The release uses a copy of that module inside the model package. Package hashes, prior results and per-start measurements are in the [4B comparison](4b-comparison.json).

Two earlier implementation choices failed qualification. Selecting cuBLASLt for the worker changed GSM8K prompt 1 at output index 54 from token 3491 to 62619. A BF16 gate kernel matched 65,280 finite BF16 SiLU inputs and three additional packed projection tensors bit for bit, then failed the package's CUDA Graph warmup under the fixed allocator. The installation uses the original BLAS and gate implementation.

## FP8 target and tree visibility

The same package operator ran with a Qwen3-8B FP8 target and DSpark proposal tree. The query groups repeat each node's own visibility row. Each of 42 short and 64 long requests reproduced its frozen output, including branches with sibling nodes. The short panel improved from 212.486 to 215.994 decode tok/s and from 184.384 to 187.083 request tok/s. The long panel improved from 107.166 to 111.341 decode tok/s and from 95.204 to 98.464 request tok/s. Model weights, tree policy and fixed grants matched the preceding service. The package uses the same operator source as the 4B release. [8B package identity, rates and grants](8b-comparison.json)

Two interleaved 4B requests returned their exact 256-token sequences after 44 and 28 dispatches. A request beyond the declared context was rejected. A subsequent request matched its reference prefix, and unload released the fixed grant. [Interleaved sessions](4b-sessions.json) · [Excluded package identities and failures](rejected.json)

## Hybrid Qwen3.5 target and MTP head

Only full-attention layers of the hybrid target and MTP head selected grouped rows. The recurrent layers retained their original state and kernels. Preparing the frozen FP32 RMS gain once used the same input conversion, RMS reduction, scaling and final cast as the ordinary Qwen3.5 layer. The implementation and its BF16 unit test are in AxonMill commit `9cefada`.

| 0.8B workload | Prior service | Grouped target | Grouped target and draft | Both with prepared gain |
|---|---:|---:|---:|---:|
| Short decode / request tok/s | 353.384 / 320.349 | 353.508 / 318.947 | 355.309 / 321.229 | 365.552 / 329.838 |
| Long decode / request tok/s | 343.121 / 329.397 | 347.478 / 332.837 | 349.619 / 335.167 | 359.899 / 345.040 |

Each arm ran the fixed 48 short and 128 long requests through one fresh process per panel. The exact output, request policy, worker grant and controller digest were checked against the corresponding prior trace. The standardized grouped release used the source in AxonMill commit `65bfa2f`; its observations are recorded separately from the initial target-and-draft experiment. [All hybrid release measurements](hybrid-comparison.json)

Four 8B cancellation offsets each produced a cancelled terminal response and an exact eight-token foreground result. With the grouped package, cancel-to-terminal time ranged from 20.15 to 49.63 ms and the next response completed in 175.32–205.00 ms after acknowledgement. Both arms retained the same grant. [Control and candidate cancellation arrivals](8b-cancel.json)

## One service with three model environments

One release binary read a local deployment with MTP, XPress and FP8 DSpark packages. The service had no `PYTHONPATH`, `MUXRT_MODEL_PYTHON` or `MUXRT_CATALOG_TOOL` override. Each deployment row bound a persistent launcher from the user's model environment. The same service loaded each model on the RTX 5060 Ti, checked the first eight tokens of the frozen request, then unloaded it and returned its grant before the next start. This verifies serial use of three independent worker environments on one GPU. [Deployment, controller digest, plan IDs and process receipts](deployment.json)

An independent Gated DeltaNet kernel check evaluated eight value-tile and warp-count combinations at verification widths three and four. The GPU comparison used seeded inputs and checked both the complete FP32 state history and the BF16 output against the current kernel. Every alternative changed at least one bit. A separate gate-fusion package failed its real fixed-pool graph warmup at both generation lengths. The release retains its existing recurrent kernels. [Kernel measurements](recurrent-tiles.json)

## Staged four-model contention

The same target and draft changes also ran inside the staged generation package. It still reported `qwen35.layer-turn` for prefill and `qwen35.int4-vocabulary` for the proposal head. The comparison kept the 42 ms service slice, fixed grants and all arrival times. Each arm executed six requests per role. All six speech deadlines of 120 ms held in each arm. Frozen generation, speech partials and final tokens, embedding vectors and decisions matched.

| Metric | Previous staged generator | Optimized staged generator |
|---|---:|---:|
| Active generation tok/s | 335.79 | 345.87 |
| ASR P95, ms | 54.92 | 59.06 |
| Generation P95, ms | 409.81 | 400.34 |
| Embedding P95, ms | 19.38 | 14.70 |
| Decision P95, ms | 10.51 | 15.13 |

One service start per arm gives six arrivals per role, so the nearest-rank P95 is the slowest observed request. On the last speech chunk, time waiting for first dispatch was 7.61/8.35 ms and time in ASR dispatches was 44.67/46.91 ms. Both contributed to the latency difference. [Timing breakdown](staged-mixed-summary.json) · [Service replies and traces](staged-mixed.json.gz)

The instrumented 4B verification stage fell from 23.579 to 22.888 ms per complete round (2.93%). The 42 requests had the same inputs, outputs, accepted counts, proposal counts, verification steps and 369 complete rounds. Draft forward averaged 3.382 ms versus 3.362 ms in the control. Proposal refinement averaged 2.218 ms in both. These CUDA-event runs use the same six boundaries and exclude four warmups. [Grouped round events](grouped-rounds.jsonl.gz) · [Diagnostic service responses](round-diagnostic/4b-short.jsonl.gz) · [Earlier instrumentation](../xpress-rounds/README.md)

The hybrid long release also interleaved two 256-token requests under a 25 ms service slice, returned the expected early-stop prefix on a later request and released its fixed grant. [Hybrid session receipts](hybrid-sessions.json)

## Release qualification with per-model launchers

The current release binary ran one fresh service per panel, four warmup requests and batch size one on the RTX 5060 Ti. All 388 frozen token sequences matched. Each panel retained its request policy and fixed grant. The two deltas compare with the highest matched observations recorded at the start of this optimization round. Measurements are single service starts per panel.

| Panel | Requests | Decode tok/s | Full request tok/s | Decode delta | Full request delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-short | 48 | 365.777 | 330.650 | +12.393 | +10.301 |
| 08b-long | 128 | 359.808 | 344.919 | +16.598 | +15.446 |
| 4b-short | 42 | 248.334 | 217.772 | +5.429 | +4.048 |
| 4b-long | 64 | 123.952 | 118.851 | +5.967 | +5.459 |
| 8b-short | 42 | 215.810 | 186.840 | +3.283 | +2.280 |
| 8b-long | 64 | 111.444 | 98.534 | +4.234 | +3.300 |

Across six panels and two rates per panel, 12/12 matched or exceeded the pre-existing highs and 2/12 matched or exceeded the highs including this round's exploratory panels. The exploratory runs include the per-model catalog crossover and a package variant that prepared the repeated attention mask once per verifier graph. The production selection was fixed before measurement. [Historical thresholds, package revisions and source paths](final-comparison.json) · [Final service traces](current-service/)

## Intel NPU service crossover

Four fresh service starts ran current, prior, prior and current on the same physical Intel NPU, using one native worker build, 113 MiB of fixed host memory, 64 warmups and 301 measured requests per start. Each produced label 3 and matched the standalone SDK. Across the 602 samples per arm, median service latency changed from 1672.89 to 1402.23 µs and the interpolated P95 from 2085.73 to 1684.24 µs. Each start rejected the incompatible queue. [Per-start statistics and binary hashes](npu-summary.json) · [Samples and profile receipts](npu-crossover.json.gz) · [Initial standalone comparison run](npu-profile.json)
