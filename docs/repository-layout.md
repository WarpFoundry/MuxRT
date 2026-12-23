# Repository layout

[Runtime guide](../docs/graph-runtime.md) · [Protocol](../docs/interfaces.md) · [Execution plan](../docs/execution-plan.md)

## Three layers

| Directory | Responsibility |
| --- | --- |
| src/platform | Rust contracts, host, dispatch, device API, instance batching and native headers |
| src/plugins | Native device implementations, execution headers and operator sources |
| src/products/muxrt | CLI, SDK, feature selection, deployment and integration tests |

CUDA workers are built from extensions. The workspace test worker in tests/fixtures/native implements the process protocol independently of the host. It is excluded from release archives. Tests use isolated temp directories and synthetic device identities.

AxonMill owns source graph import and offline selection. The runtime accepts an explicit native executable or a bound device provider. The runtime rejects source graphs and never launches an offline importer. Generation from a prepared directory is independent of the build prefix.
