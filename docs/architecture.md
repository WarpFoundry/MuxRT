# How a request runs

A local checkpoint goes through native import once. Each new request then uses the [runtime](graph-runtime.md) to allocate a session and choose work for the GPU. [Hyperflare design notes](hyperflare-adoption.md) describe which ideas have been evaluated independently.

```mermaid
flowchart TD
    W[Local weights] --> I[Native import]
    A[AxonMill offline] --> I
    I --> P[Deployment and execution plan]
    C[CLI or SDK] --> H[Rust host]
    H --> S[Admission and scheduling]
    S --> E[Instance executor]
    P --> E
    E --> G[Native CUDA worker]
    G <--> K[KV cache and recurrent state]
    G --> R[Progress and generated tokens]
    R --> H
```

| Owner | Responsibility |
|---|---|
| [Host](interfaces.md) | Accept requests, expose progress and return results. |
| [Scheduler](multi-model-execution.md) | Admit work against resource limits and decide which instance runs next. |
| [Executor](execution-plan.md) | Use a compatible plan and track work submitted to an instance. |
| [Device and model implementations](native-execution-boundaries.md) | Execute prefill and decode, manage device buffers and update session state. |

The same deployment can serve different prompt lengths and session histories.
Offline preparation fixes the available artifacts. The host still makes
scheduling decisions as requests arrive. A device implementation can change
its execution strategy without changing the client protocol.

See the [source map](repository-layout.md) for code ownership and
[AxonMill](https://github.com/WarpFoundry/AxonMill/blob/main/docs/architecture.md)
for graph preparation.
