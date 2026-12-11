# Documentation

Documents are grouped by what they are for. Guides and architecture docs describe the
current tree; records describe what was measured and when, and are not rewritten when
the code moves on. Superseded plans live in [archive/](archive/README.md).

## Guides

| Document | Read it to |
| --- | --- |
| [first-chat.md](first-chat.md) | Package a Hugging Face checkpoint and chat with it on one NVIDIA GPU. |
| [running-models.md](running-models.md) | Run the CPU example, then real models; configure caching. |
| [deployment.md](deployment.md) | Write deployment rows and set per-device memory quotas. |
| [interfaces.md](interfaces.md) | Use the Rust SDK, the native/OpenAI/Anthropic HTTP routes and the logs. |
| [model-packages.md](model-packages.md) | Package a model, its operators and device plugins (ABI 1). |
| [cloud-releases.md](cloud-releases.md) | Deploy an optimizer's published release. |
| [lightweight-model-deployment.md](lightweight-model-deployment.md) | Follow the plan for hardware-optimized lightweight models. |
| [upstream-model-compatibility.md](upstream-model-compatibility.md) | Reuse upstream weights and operators. |

## Architecture

| Document | Covers |
| --- | --- |
| [repository-layout.md](repository-layout.md) | The three layers, where code goes, boundary checks, how to run tests. Start here. |
| [multi-model-execution.md](multi-model-execution.md) | Execution layers, admission, dispatch and memory scheduling across models. |
| [layered-plugin-architecture.md](layered-plugin-architecture.md) | Design rationale and stage record for the platform / plugin / product split. |

## Baseline

| Document | Covers |
| --- | --- |
| [requirements.md](requirements.md) | Product scope and overall architecture, confirmed 2026-11-27. |
| [development-plan.md](development-plan.md) | The development plan built on that baseline. |

## Records

| Document | Covers |
| --- | --- |
| [acceptance.md](acceptance.md) | Requirement → implementation → commit mapping and hardware acceptance. |
| [test-results-summary.md](test-results-summary.md) | One-page index of every archived result, with sources. |
| [results.md](results.md) | Local measurements in full: models, latency, memory. |
| [speculative-decoding-results.md](speculative-decoding-results.md) | Speculative decoding qualification. |
| [speculative-decoding-references.md](speculative-decoding-references.md) | Prior work behind the proposer/verifier split. |

Raw data behind the records is in [replays/evidence](../replays/evidence); the scripts
that produced it are under [replays](../replays/README.md).
