# MuxRT documentation

| I want to… | Start here |
|---|---|
| Run a local model | [First run and troubleshooting](getting-started.md) |
| Check compatibility | [Supported models](supported-models.md) |
| Understand the design | [Architecture](architecture.md) |
| Compare performance and accuracy | [English measurements](measurements.md) · [中文实测](measurements.zh-CN.md) · [Method](benchmarks.md) |
| Reproduce a result or contribute | [Development](development.md) |

[Project home](../README.md) · [简体中文](../README.zh-CN.md) · [Reference](reference/README.md) · [Archive](archive/README.md)

MuxRT runs BF16 autoregressive text models on one NVIDIA GPU. Start with the
[decoder guide](graph-runtime.md) for the supported Linux distribution.
[AxonMill](https://github.com/WarpFoundry/AxonMill) prepares graphs offline.
You can skip it when loading a supported SafeTensors checkpoint directly.

## Run a model

| Task | Start here |
|---|---|
| Check model support, run chat or generate from a bundle | [Runtime and support matrix](graph-runtime.md#supported-models) |
| Run a prepared deployment from the command line | [运行模型](running-models.md) |
| Import a checkpoint or choose an offline graph frontend | [Upstream model compatibility](upstream-model-compatibility.md) and [AxonMill guides](https://github.com/WarpFoundry/AxonMill/tree/main/docs) |
| Set memory quotas and route several models | [部署与配额](deployment.md) |
| Use the SDK, local service or request protocol | [接口和日志](interfaces.md) |
| Inspect trusted packages and external releases | [模型包与插件](model-packages.md) and [release artifacts](cloud-releases.md) |

The [full native chat guide](first-chat.md) includes optional adapters.
Image, audio and diffusion examples require a different build and are outside
the decoder release.

## Understand the engine

Read the [source map](repository-layout.md) before changing a module.
[Execution plans](execution-plan.md) define the artifact boundary.
[Native execution boundaries](native-execution-boundaries.md) describe the
device path. For design history, see [plugin layers](layered-plugin-architecture.md),
[multi-model scheduling](multi-model-execution.md) and the
[lightweight deployment plan](lightweight-model-deployment.md).

The [requirements](requirements.md) define scope and acceptance.
The [development plan](development-plan.md) also records earlier milestones.
Use the [contribution guide](development.md#contributing) for local checks.
For private reports, see [reporting a vulnerability](reporting-vulnerabilities.md#reporting-a-vulnerability).

## Verify a claim

- [Measurement index](../replays/README.md) links the current reports and their limitations.
- [Comparison protocol](native-comparison.md), [Hyperflare review](hyperflare-review.md) and [implementation notes](hyperflare-adoption.md) explain baseline choices.
- [Acceptance log](acceptance.md) tracks implementation decisions and prior verdicts by revision.
- [Early results](results.md), [test summary](test-results-summary.md), [speculative decoding experiments](speculative-decoding-results.md) and [references](speculative-decoding-references.md) describe earlier work. Check the recorded revision before running an old command.
- [Archived plans](archive/README.md) preserve superseded designs.
