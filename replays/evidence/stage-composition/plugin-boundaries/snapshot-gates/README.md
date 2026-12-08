# Stage binding and physical workspace ownership

A model release selects its recurrent gate implementation when the verification stage binds. The candidate stores the two gate outputs in verifier-owned buffers and stages the gate inputs at stable addresses for CUDA Graph replay. Each capture owns its storage. The model still uses the existing cooperative prefill provider. The host schedules the same work and has no knowledge of the gate kernel.

To rebuild a measured package from the corresponding short or long recurrent release, use the MuxRT package builder and the AxonMill runtime at commit `0bdead3`. Each rebuilt manifest and its 33 declared files matched the installed short or long package byte for byte. Unchanged weights are hard-linked.

```sh
python3 -m replays.benchmarks.stage_composition.mtp_recurrent_package \
  "$STAGED_RELEASE" "$NEW_RELEASE" "$AXONMILL/axonmill/runtime" --paired-gates
```

## Single-provider comparison

On the RTX 5060 Ti, the service ran baseline, candidate, candidate and baseline in that order for each panel. Each start used batch one, the same release controller, fixed grant, worker CPU affinity, prompts and stop policy. Rates pool tokens and elapsed time across both starts in each arm. All 352 candidate outputs and 352 control outputs matched their references. An initial attempted capture without static input staging failed at startup and is excluded from throughput measurements. [Rates by start](crossover.json) · [Traces and receipts](suite/crossover)

| Panel | Requests per arm | Baseline decode / whole request, tok/s | Paired gates decode / whole request, tok/s |
| --- | ---: | ---: | ---: |
| Short | 96 | 367.28 / 330.82 | 371.65 / 335.74 |
| Long | 256 | 362.16 / 347.42 | 365.24 / 349.81 |

With three interleaved requests, 50 tensors per request matched whole prefill exactly. The cases checked ordinary generation, stopping on the first token, a one-token request, and release of a partially completed prefill. The model-package test also compared graph replay against eager BF16 sigmoid and FP32 softplus over strided inputs at three shapes. [Session receipt](prefill-states.json)

A separate one-start screen tried a packed tile winner in the BF16 prediction head. Short-panel decode changed from 248.95 to 248.87 tok/s for 4B and from 216.23 to 216.36 for 8B. The release qualification retains the previously deployed heads on both models. [Screen traces](suite/head-screen)

## Memory domains

A provider named the CUDA execution queue `graphics-slot` and exposed the original physical GPU UUID. The service and SDK both produced the expected affine result. The elastic service charged the measured 28 MiB terminal workspace to that UUID. With the fixed profile, five fresh service starts measured, reused, invalidated and recovered the calibration according to the worker dependency identity. [GPU observations](tier-domain.json)

The same release controller also ran three denoising steps on the Intel NPU under its PCI queue name and a site-defined queue name. Each service instance confirmed the same host grant and produced the same latent. The offline SDK exercised the site-defined registration. [NPU receipts](npu.json)

## Release qualification

The six serial batch-one service starts used controller SHA-256 `49cbf8b6aec1759984044a86b06153d4caf830c629aa4624e9ffccf787baddc3`. Every generated sequence matched its frozen reference (388/388). The comparison uses the best previously archived service result for each metric at the same inputs, outputs, device and request policy. The crossover and candidate screen above are part of this experiment and excluded from historical thresholds. [Rate calculation and source of each high](suite-report.json) · [Worker and controller receipts](suite)

| Model and workload | Decode tok/s | Whole-request tok/s | Decode vs previous high | Whole request vs previous high |
| --- | ---: | ---: | ---: | ---: |
| 08b-long | 365.21 | 350.01 | +0.791% | +0.716% |
| 08b-short | 371.05 | 334.41 | +0.663% | +0.422% |
| 4b-long | 124.17 | 119.06 | -0.062% | -0.068% |
| 4b-short | 248.97 | 218.44 | -0.087% | -0.010% |
| 8b-long | 111.75 | 98.43 | -0.203% | -0.548% |
| 8b-short | 216.07 | 187.08 | -0.173% | -0.222% |

Four of twelve rates reached the previous high. Run the strict comparator against this commit's evidence archive to reproduce its nonzero exit status.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/snapshot-gates/suite \
  --prior-archive replays/evidence --require-highs
```

Six coincident groups ran ASR, generation, embedding and decision work on one GPU. All outputs matched the prior replay, cancellation succeeded and fixed grants stayed in place. Audio completed within its 120 ms target in every group, with a nearest-rank P95 of 54.59 ms (54.56 ms previously). Generation delivered 356.02 tokens per active second (353.22 previously). [Latency and output comparison](mixed-summary.json) · [Mixed service trace](mixed.json.gz)

The BF16 Omni Thinker returned the reference text tokens for image, audio and combined prompts. An image request and an audio request interleaved on the same worker and reproduced their isolated outputs. This run covers Thinker text generation. [Stage bindings and multimodal results](omni.json)

The Rust workspace passed 171 tests and the SDK-only build passed 20. Seven package binding, placement and request-policy tests passed, as did three CUDA decoder-kernel tests. The warm-recheck regression exercises both an aliased and a canonical device queue with resident memory below and above the retained peak.
