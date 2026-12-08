# Plugin ownership from deployment to worker retirement

## Architectural acceptance

| Question | Evidence |
| --- | --- |
| Can a host replace a device provider for a cloud release? | In the release-index regression an external ABI 1 provider claims the same ID and a graph-shaped target as a builtin. Both catalog generation and direct deployment resolve to the external worker and its blob option. The fixture exercises binding. The physical NPU test below exercises execution. [Release index regression](../../../integration/release_index.py) |
| Can a package alter its resolved stage selection inside the worker? | A package that mutates a selected provider ID fails during activation. A positive fixture installs batch and warmup hooks during binding, and the prompt-lookup test uses the selected verifier. [Worker protocol regression](../../../../tests/plugins/task_runner.py) |
| Can independent packages run from a minimal installation? | An installation with no bundled model descriptors drives a GPU denoiser through CLI, SDK and service. The packed and dense layouts match their own mathematical controls. [Installed package replay](packaged-models.json) |
| Can several tasks share a GPU within their fixed allocations? | One service runs generation, speech, embedding and decisions. Check the audio arrivals, isolated outputs, stage bindings and fixed grants. [Mixed workload](mixed.json.gz) |
| Does the native NPU path still work? | The SDK and service execute a packaged classifier on the physical Intel NPU. The run also covers invalid input at warmup, per-device memory profiling and the observed busy counter. [NPU results](npu.json) |
| Does retirement belong to the right instance? | The replay attempts to deliver a delayed CUDA result through the retired worker channel while its replacement serves the same plan and request ID. Only the replacement advances the request and the final stop releases its fixed grant. A separate elastic queue replay observes SIGKILL for both retired PIDs and verifies an independent worker survives. [Fixed grant and late reply](replacement.json) · [OS exit receipts](idle.json) |

The mixed GPU run delivered all six audio boundaries within the 120 ms target. The largest delay was 66.90 ms. All 18 peer requests matched their isolated outputs and the fixed grants remained identical. The native NPU classifier returned class 3 in both entry points. Its median request latency was 1.81 ms across 301 timed requests after 64 warmups.

The installed pruned INT8 4B package reproduced all six archived chat results and the full top-128 distribution in each of two worker environments. The warm median was 318.99 ms with the original launcher and 319.05 ms with the alternative launcher. The archived reference for these inputs is 323.34 ms. [Original environment](qualified-int8-original.json.gz) · [Alternative environment](qualified-int8.json.gz)

## Language performance

Each language service replay pins its worker to CPUs 0–7 and uses batch one and four warmup requests. Timings include transfer through the public service. Each trace is checked against the frozen input IDs, output IDs, request order, stop policy, worker CPU placement and fixed grants. The throughput calculations divide total delivered tokens by total elapsed time for the panel. The decode rate excludes the first token. [Model panels and previous peaks](language-summary.json) · [Controller identities and individual requests](language/) · [Mixed, NPU and language summary](summary.json)

The final controller reproduced all 388 token sequences. Its twelve rates were 0.088–0.385% below the corresponding best observation. The comparison uses the largest rate per panel and metric across the published history, the two [intermediate builds](intermediate.json.gz) and the short crossover where applicable. A single final start per panel cannot establish the cause of these sub-percent differences.

The separate 0.8B short crossover alternates the historical peak controller and the previous release controller in history/current/current/history order. Both run the same installed package and shared worker code. Each start covers all 48 requests. It measures controller variation at that package revision. The final engine has its own six-panel replay above. [Crossover rates](short-crossover.json) · [Four starts](short-crossover/)

## Reproduction

Run the Rust workspace tests with `cargo test --workspace --locked`. Run the binding and activation tests from the repository root with `python3 -m replays.integration.release_index` and `python3 -m unittest tests.plugins.task_runner`. Device replay entry points are [external model packages](../../../integration/packaged_models.py), [mixed arrivals](../../../benchmarks/decoder_contention/mixed.py), [native NPU warmup](../../../plugins/npu_warmup.py), [late replies](../../../runtime/fixed_delayed_reply.py) and [idle worker exits](../../../runtime/idle_worker_exit.py). Their command-line arguments identify the local release, worker environment and hardware. Language replay uses [the frozen panel runner](../../../benchmarks/stage_composition/panel.py).
