# Worker plugins and physical allocator domains

The machine controller grants capacity in physical memory domains. The device provider resolves the CUDA domain for a compute queue. The instance uses that domain for its allocator environment, calibration and fixed pool. For a provider-owned allocation the worker supplies its physical backing receipt at startup. [Provider resolution](../../../../../src/plugins/devices/cuda/native/src/lib.rs) · [SDK contract tests](../../../../../src/products/muxrt/tests/sdk_plan_contract.rs)

## Device and family checks

- On the real CUDA GPU, a catalog named the execution queue `graphics-slot`. The profile reported the physical GPU UUID. The service and offline SDK both returned the expected weighted projection. Of five service starts, three measured the workload and two reused the matching identity. The test exercises an explicitly resolved catalog and an opaque worker launcher. [Profile receipts](profile-alias.json)
- A three-stage diffusion package ran on the Intel NPU through the built-in queue and a site-named queue. Both workers backed a 145 MiB host grant and produced the same latent. The site-named queue also worked through the SDK. The driver busy counter advanced in all three runs. [NPU receipts and outputs](npu.json)
- The BF16 Omni Thinker bound audio, vision and text stages. Image, audio and combined inputs each matched the reference token sequence. An overlapping image and audio pair matched its isolated outputs. This covers text output. [Omni replay](omni.json)
- Six coincident groups submitted generation, speech, embedding and decision requests on one GPU. Outputs matched isolated execution, grants remained fixed and cancellation passed. Audio P95 was 54.56 ms with zero misses of the 120 ms target. [Mixed summary](mixed-summary.json) · [Trace](mixed.json.gz)

## Decoder plugin ownership

Linear and tree verification helpers live with the optional decoders. Existing ABI 1 worker imports continue to resolve. For a tree, DSpark and DFlash share an instance-local table for accepted row selection. Dense paths use slices and forked paths reuse device indices. Each request retains its own output and next-round features.

The short 8B DSpark crossover used the same controller, weights, generation policy and 42 frozen requests at each of four starts, in baseline, candidate, candidate, baseline order. All sequences matched. Across 84 requests per arm, decode throughput changed from 216.31 to 216.27 tok/s and end-to-end throughput from 187.30 to 187.29 tok/s. These measurements establish output parity and do not demonstrate a speedup. [Crossover](crossover.json) · [Receipted traces](suite/crossover)

## Release qualification

The final controller at `0030621` reproduced all 388 frozen Qwen outputs. 2 of 12 decode and request rates reached their corresponding historical high. The largest gap was 0.223% on 08b-short (decode_tok_s). Each panel has one measured service start. Fixed hardware, request policy, worker CPU placement, trace digest, controller digest and selected release were checked in the archived receipts. [Final report](suite-report.json) · [Traces](suite)

The intermediate controller containing the physical-pool startup fix also ran all six panels. The final six-panel replay, four-task mix, NPU, Omni and CUDA queue alias tests use the allocator environment correction at `0030621`. The language and mixed traces include the digest of the active controller. [Intermediate report](startup-suite-report.json) · [Intermediate receipts](suite/startup-fix)

Run the strict comparison from the repository root.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/physical-pools/suite \
  --prior-archive replays/evidence --require-highs
```

The workspace passed 170 Rust tests and the SDK-only configuration passed 20. The optional model worker passed 33 decoder tests. The release-local binding, worker-timing and request-policy suites passed 11 tests. The CPU registry fixture verified cold installation, digest rejection and offline reuse after the measured GPU instances had stopped. Its synthetic 128 MiB catalog would conflict with their real host-memory grants.
