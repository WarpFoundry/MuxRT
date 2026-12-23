# Reuse draft ranking biases under the same fixed grant

An 8B DSpark release binds the ranking function in its proposal stage. The AxonMill provider in commit `7baf5ca` caches each previously computed BF16 bias row by token. Two slots per set and one least-recently-used way bit stored as an int32 per set let different tokens with the same direct-map index share the cache. The 256-row bias table stays the same size. The candidate uses 512 additional bytes of device metadata on this release. The target verifier, proposal horizon, greedy acceptance logic and MuxRT worker protocol are unchanged.

The MuxRT qualification builder can select this provider independently of the prefill stage. It retains the input release's files, ordinary autoregressive target, warmup cases and other slots. All 54 original files in the long package and 55 in the short package were hard-linked during qualification. The short package's older target needed a separate loader for its new rank slot. The long target already provided the slot. [Builder](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/markov_rank_package.py) · [File and implementation identities](files.json)

## Ranking and service comparisons

An instrumented long-panel start logged the previous-token inputs from each already-read proposal packet. A replay of 19,845 inputs from 2,835 tree rounds, starting with empty tags, gave 14,517 hits (73.15%) with direct mapping and 15,464 (77.92%) with two ways. These counts describe the observed key sequence, including startup and warmups. Timed releases did not log keys. A separate captured GPU test forced collisions and checked both output choices against a full stable sort and checked live cache tags on every replay. The isolated tile sweep also checked that the five tested tile widths reproduced the original choices on the loaded checkpoint. [Key sequence](rank-inputs.json.gz) · [Replacement simulation](cache-replay.json) · [Captured collisions](collision.json) · [Tile measurements](rank-tiles.json.gz)

The RTX 5060 Ti runs used batch one, four warmup requests, worker CPUs 0–7, and serial service starts. Every paired row had the same input, output tokens, verification count and proposed and accepted token counts. Each worker held a 15,360 MiB CUDA grant and 2,048 MiB host grant. The short panel had 42 requests and the long panel had 64 per start. Pooled rates divide the total tokens by the summed elapsed time. The exploratory `assoc` release replaced the local module. The final `qualified` release installed the separately named provider and kept the source profile's exports.

| Panel | Release | Decode tok/s by start | Pooled decode tok/s | Pooled whole-request tok/s |
| --- | --- | --- | ---: | ---: |
| long | control | 112.218 / 112.224 | 112.221 | 105.356 |
| long | assoc | 112.451 / 112.465 | 112.458 | 105.578 |
| long | qualified | 112.453 / 112.437 | 112.445 | 105.564 |
| short | control | 217.703 / 217.705 | 217.704 | 188.397 |
| short | assoc | 218.202 / 218.242 | 218.222 | 188.716 |
| short | qualified | 218.234 / 218.187 | 218.210 | 188.744 |

[Paired rates, release IDs and counters](ranking-report.json) · [Raw service traces and startup receipts](ranking/)

The local model library retained a profile only when both final starts exceeded both control starts on both rates. Resolving the two installed deployment files reproduced the measured plan IDs. The deployment names and exact plan IDs are recorded in the [installation result](installed.json).

## Six frozen panels

The primary 8B measurements use the first final-package start for each panel. The other four panels use their established deployments. Comparisons are against the archived high for each metric before this campaign. The run matched 388 complete token sequences and met 5 of twelve historical throughput highs. Cells report current / preceding high. [Full comparison](language-report.json) · [Primary runs](language/)

| Panel | Requests | Decode tok/s | Whole-request tok/s |
| --- | ---: | ---: | ---: |
| 08b-long | 128 | 366.931 / 367.154 | 351.589 / 352.005 |
| 08b-short | 48 | 372.604 / 373.291 | 336.052 / 337.126 |
| 4b-long | 64 | 124.681 / 124.725 | 119.585 / 119.622 |
| 4b-short | 42 | 250.172 / 250.159 | 219.425 / 219.456 |
| 8b-long | 64 | 112.453 / 112.267 | 105.569 / 105.418 |
| 8b-short | 42 | 218.234 / 217.951 | 188.791 / 188.594 |

## Shared verifier experiment

A separate experimental verifier provider encodes the ordering of BF16 scores and their first vocabulary index into integer tile results. The captured reduction was compared with eager argmax at four widths, including NaNs, tied scores, infinities and signed zero. It then ran inside the 4B XPress and 8B DSpark releases using the same greedy-token slot. This screen has one full service start per configuration. The primary six-panel run above retains its preceding verifier. [Isolated device measurements](head/reductions.json.gz) · [Service comparison](head/report.json) · [Implementation and traces](head/)

| Panel | Primary decode | Primary whole request | Experimental decode | Experimental whole request |
| --- | ---: | ---: | ---: | ---: |
| 4b-short | 250.172 | 219.425 | 249.983 | 219.199 |
| 4b-long | 124.681 | 119.585 | 124.688 | 119.587 |
| 8b-short | 218.234 | 188.791 | 218.279 | 188.767 |

## Activation ownership and other workloads

A device context that consumed a stage selection while opening its device previously removed it from the model factory's configuration. The worker now gives device initialization its own plan copy. The model factory, device factory and stage binder each received the selected projection in the regression. All 19 focused Python cases passed, together with 185 Rust workspace and 20 SDK-only tests. [Worker change](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/package_worker.py) · [Protocol regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/task_runner.py)

The offline SDK ran the optimized and the ordinary 8B profile with the same three prompts. Both returned the same eight reference tokens per prompt. A provider offering an incompatible version was rejected before a service socket appeared. The physical Intel NPU reproduced its three-step denoiser through the SDK and service under a 145 MiB shared grant. A launch short of 45 MiB was denied while its peer continued. Omni matched the image, audio and combined reference outputs and interleaved independent sessions. [SDK outputs and rejected binding](sdk.json) · [NPU](npu.json) · [Capacity denial](npu-denial.json) · [Omni](omni.json.gz)

The four-role service replay used its previous four model releases and fixed grants on the GPU. It reproduced every peer control, handled cancellation and met all six 120 ms audio deadlines, with a worst scheduled-to-completion time of 38.49 ms. It attained 0/5 records against 189 matched starts. This workload uses a 0.8B generation model. [Mixed service trace](mixed.json.gz) · [Historical metrics](mixed-history.json)

A separate service replay timed out a CUDA worker, reused the plan and request ID on its replacement, and attempted to deliver the original result. The replacement returned 14, served a follow-up request with result 18 and released its fixed grant on stop. The retired result was 6. The CPU protocol replay exercised separate, combined and streaming worker commands. [CUDA worker and lease receipts](replacement.json) · [CPU replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/delayed_worker_reply.py)

## Reproduce

Build an optional release on the checkpoint filesystem. Use the original wide-rank long release or tile-128 warmup short release as input. Select the resulting directory under the `dspark` profile through the normal service or SDK. Source files in the input package and default deployment remain available.

```sh
python3 -m replays.benchmarks.stage_composition.markov_rank_package \
  "$SOURCE_PACKAGE" "$NEW_PACKAGE" "$AXONMILL/axonmill/runtime"
```
