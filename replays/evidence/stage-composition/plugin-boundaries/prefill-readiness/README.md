# Readiness owned by a model stage

MuxRT resolves the selected stages before serving traffic. A Python package can register a readiness callback during model construction or stage binding, using the ID declared in the target's `plugin_warmups`. The activation collects these callbacks together with any probes exported by the final runner. The worker invokes each declared probe during startup. Its ordinary inference path calls the same task runner as before. A package using native workers can implement its own readiness command. [Python activation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/activation.py) · [Package contract](../../../../../docs/model-packages.md)

The integration fixture binds a sensor stage, then wraps its target in an adapter that exposes just prediction. Both service and SDK wait for the sensor callback before the first successful reading. A second package that claims the same callback twice fails startup while the first model continues returning its calibrated result from the same PID. [Fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

## FP8 startup and first use

The RTX 5060 Ti service runs one request at a time with fixed GPU and host grants. The 8B DSpark package uses a pinned FP8 projection kernel. Its Triton tuner keys configurations by input/output features and row tile. The tile for prompt rows rounds up to a power of two between 16 and 128. The package selects an optional prefill provider to persist tuning when loading that kernel and exercise its reachable tiles before readiness. It uses the deployment context to bound the shapes. The operator-specific policy lives in AxonMill commit `8af3255`. Other packages can register different preparations through the same MuxRT interface.

The previous release took 5.70 seconds before the first token of the first 57-token prompt on its 8B long panel. That prompt accounted for 339 ms of the 339 ms aggregate difference in time before first token against the preceding best whole-request run. In the controlled diagnostic, two identical launches had the same worker, weights and 12 frozen long-panel requests. Both started with compiled binaries available. The first had an empty results cache for autotuning. Its run produced 12 tuning records. The second reused them. The measured request interval for first token includes client, queue and worker time. [Matched startup and request measurements](startup.json) · [Per-request traces](suite/diagnostics)

| Diagnostic | Manual start to ready | First token of the 57-token prompt | Sum of 12 request times |
| --- | ---: | ---: | ---: |
| Empty tuning cache | 26.60 s | 5,374 ms | 16.10 s |
| Restart with the tuning cache | 14.62 s | 45 ms | 10.77 s |
| Explicit prefill preparation, same cache | 21.17 s | 37 ms | 10.77 s |

The third diagnostic also prepared the 32-row tile, which the 12 measurement prompts had not exercised. With the scoped package implementation and the normal worker launcher, a full 64-request run took 51.44 seconds to reach readiness the first time and 7.16 seconds on a second process start. Summed request times were 85.38 and 85.36 seconds, respectively. Four warmup requests and service creation precede the measured request panel. Start-to-ready time excludes service creation. Both starts reproduced the same 64 reference sequences and used the same fixed grants. [Startup receipts](startup.json)

Build the optional model package on the checkpoint filesystem with the stage-bound 8B FP8 verifier as input. Select the resulting directory in a GPU deployment through the normal SDK or service.

```sh
python3 -m replays.benchmarks.stage_composition.fp8_prefill_package \
  "$STAGED_RELEASE" "$NEW_RELEASE" "$AXONMILL/axonmill/runtime"
```

## Verification layout experiment

Separately, a CUDA Graph variant combined verifier mask construction, physical KV positions and rotary positions in one kernel. At one independent start per arm, 8B long decode moved from 111.95 to 111.99 tok/s and short decode from 216.32 to 216.40. For 4B short decode it moved from 249.08 to 248.94. These small changes went in different directions. The release comparison uses the original layout implementations. [Per-start traces and bindings](suite/layout-screen)

## Ownership across processes and devices

A timed-out CUDA worker attempted to deliver an old result after its replacement had started serving the same plan and request ID. The replacement returned its own output, answered the follow-up request, and released its grant on stop. Two Intel NPU queue names executed the same three denoising steps through fixed host backing. The external queue also ran through the offline SDK. On CUDA, Omni bound vision, audio and text stages and reproduced the isolated image, audio and combined outputs. Two interleaved sessions on the same worker kept their results separate. [Retired CUDA worker](retired-worker.json) · [Intel NPU](npu.json) · [Omni Thinker](omni.json)

## Six-panel release comparison

The final service runs used the context-bounded FP8 readiness provider on 8B, the existing snapshot-gate provider on 0.8B and the existing XPress graph on 4B. Each service reproduced its frozen greedy sequences. Rates pool tokens over elapsed time at batch one. The historical comparison uses the best matched result for each metric in the archive at the parent commit. Startup time is separate. The initial 0.8B short replay preceded the ABI wrapper compatibility adjustment and is retained under `suite/intermediate`. [Rates and sources](suite-report.json) · [Final receipts](suite)

| Panel | Exact requests | Decode tok/s | Whole-request tok/s | Decode delta | Whole-request delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 08b-long | 128 | 365.25 | 350.12 | -0.032% | +0.011% |
| 08b-short | 48 | 371.28 | 335.37 | -0.115% | -0.170% |
| 4b-long | 64 | 124.23 | 119.13 | -0.011% | -0.011% |
| 4b-short | 42 | 249.11 | 218.51 | -0.032% | +0.024% |
| 8b-long | 64 | 111.86 | 104.91 | -0.099% | +5.997% |
| 8b-short | 42 | 214.66 | 186.03 | -0.825% | -0.783% |

3 of 12 metrics reached the previous high. The strict comparator returned 1.

In the four-model GPU replay, six coincident groups ran generation, streaming ASR, embedding and decision requests. The audio target was 120 ms. The largest of six audio completion latencies was 50.96 ms, with 0 misses. All reference outputs and fixed grants matched. The service completed cancellation. [Workload comparison](mixed-summary.json) · [Service trace](mixed.json.gz)

The Rust workspace passed 171 tests, the SDK-only configuration passed 20, the Python stage/adapter and request-policy suites passed 16, and the FP8 provider tests passed two. Run the strict comparison at this commit with the command below.

```sh
python3 -m replays.benchmarks.stage_composition.whole_release_report \
  --runs replays/evidence/stage-composition/plugin-boundaries/prefill-readiness/suite \
  --prior-archive replays/evidence --require-highs
```

## Captured 4B candidate selection

A separate XPress package kept all six refinement passes and their BF16 matrix projections. During CUDA Graph capture it allocated reusable candidate buffers and combined score addition, tie-breaking and token ID selection in a Triton kernel. On 42 short requests, decode and whole-request throughput reached 249.24 and 218.62 tok/s, compared with 249.11 and 218.51 for the release above. On 64 long requests the rates reached 124.28 and 119.21, compared with 124.23 and 119.13. All input and output sequences matched. Each variant ran once per panel, so these small gains still need repeated paired runs. The release comparison above uses the existing published XPress package. [Screening traces](suite/proposal-screen)

To reproduce the screened package, copy the matching GraphHead package into a new package directory, apply the [operator patch](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/plugin-boundaries/prefill-readiness/proposal-choice.patch) with `patch -p1`, and add `gathered_choice.py` to the manifest's file list and the selected target's file list when present. The short and long packages use the same implementation.
