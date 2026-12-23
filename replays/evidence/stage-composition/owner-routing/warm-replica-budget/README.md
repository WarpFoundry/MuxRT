# Warm replica scheduling and embedded package activation

The dispatch regression submits a 60 ms request while a GPU turn holds an 80 ms slice. A CPU stream retains one seat at an input boundary. With a second seat and enough opening memory the GPU keeps 80 ms and the dispatcher opens the peer on the CPU. With a full session table or only 60 MiB of CPU capacity the GPU receives the competitor limit. A second runnable request also preserves the limit until admission assigns the seat. [Public dispatcher test](../../../../../src/platform/crates/dispatch/tests/admission.rs)

The embedded Python package regression activates an empty binding and an installed operator in two fresh workers. Both produced the expected outputs without importing the release initializer. Existing tests exercise shared Python type identity under a release-local runner adapter. [Stage activation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py) · [Runner adapters](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/task_runner.py)

## Device execution

The real four-task replay uses one RTX 5060 Ti and six simultaneous arrival groups per start. The controller comparison ran in previous/current/current/previous order. Two additional starts use the final controller and Python worker. The final two starts and the previous two starts appear below. These jobs share one GPU. The independent replica case above uses synthetic dispatcher inputs. [Complete traces](mixed.json.gz) · [Pooled and per-start metrics](mixed-summary.json) · [Historical comparison for the final start](mixed-history.json)

| Metric | Previous | Final |
| --- | ---: | ---: |
| asr scheduled-to-completion p95 (ms) | 34.56 | 36.59 |
| generation scheduled-to-completion p95 (ms) | 368.22 | 370.14 |
| embedding scheduled-to-completion p95 (ms) | 14.16 | 12.96 |
| decision scheduled-to-completion p95 (ms) | 14.41 | 13.15 |
| Generation tokens per active second | 362.06 | 362.49 |

All starts retained the fixed grants, matched the frozen token and embedding outputs, and met the 120 ms ASR target. Each pooled latency has 12 samples per role. The traces also record submission jitter and intermediate controller-only results.

Diffusion and speech ran on the same GPU in four starts with whole-package and stage binding settings. The checked outputs include latents, tokens and transcripts. Omni ran image, audio and joint requests with the frozen stage bindings and grant. The Intel NPU returned its wider graph grant and executed again after readmission. [Diffusion](diffusion.json.gz) · [Omni](omni.json) · [NPU](npu.json)

## Generation performance

All 388 requests across six panels reproduced the frozen output tokens. 0 of 12 throughput values reached their matched historical highs. The largest shortfall was 0.400%. Each panel has a trace and activation receipt in this directory. [Per-panel rates and historical sources](language.json) · [Build identities](builds.json)
