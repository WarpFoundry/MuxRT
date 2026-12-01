# Lightweight model deployment plan

First draft, 2026-12-01. The first release should let an operator point MuxRT at a local model directory, select GPU or NPU, and run it through the SDK or shared service. This requires an installed implementation compatible with the architecture, weight layout, task and device. The implementation can be installed once and reused across compatible checkpoints.

## What the user supplies

| Deployment | User supplies | Source of the forward pass | Dependencies on the edge device |
| --- | --- | --- | --- |
| Standard checkpoint with a native plugin | Local directory with weights, configuration and task assets such as a tokenizer | Installed architecture plugin or a compatible precompiled device graph | MuxRT, the plugin, required native libraries and the device driver |
| Standard checkpoint with optional Transformers support | The same local directory and a supported task | The task-appropriate model class from the installed Transformers version | An explicitly configured worker environment with Python, PyTorch and Transformers |
| Custom architecture, pruning or quantization | A package containing its entry point, compatible weights and any special operators | The model publisher's compiled C++/Rust worker or Python implementation | Only the dependencies used by the selected package target. A custom PyTorch model can omit Transformers |

Use the native path for the default distribution. Prepare executable packages or supported device graphs on the development machine. A deployment can also explicitly select a Python worker. An unresolved combination should report which architecture, layout, dependency or device target is missing. Startup must work offline and must respect the chosen device. A raw checkpoint alone is sufficient only when a matching implementation is already available.

## What exists today

The package ABI already supports a compiled executable and a Python worker. The Rust scheduler and both public execution paths share resource accounting. The external Qwen worker uses its own text forward and a Transformers tokenizer. The 4B pruned W8 package, four small GPU tasks and Intel NPU fixed allocations have regression evidence. Today's catalog builder and device probes still use Python. A clean Python-free installation and a general local Transformers adapter are pending. [Package loader](../src/runtime/model_package.py) · [Native worker example](../examples/native_projection) · [Acceptance records](acceptance.md)

A separate experiment loaded local Qwen3.5-0.8B weights with Transformers 5.3.0 and replaced the activation in 24 MLP layers with SGLang's standalone SiLU-and-multiply kernel. Four greedy tokens matched on one prompt. The maximum first-position logit difference was 0.171875 in BF16. That experiment ran outside the MuxRT scheduler. The earlier MuxRT worker experiment exercised individual operators. Throughput and fixed-memory behavior of the combined path still need measurement. [Operator probe](upstream-model-compatibility.md)

## Module responsibilities

- **Package loading** resolves an explicit package or an installed adapter for a raw directory. Reuse the existing manifest, revision and worker ABI. Match declared task and architecture, then check tensor shapes, quantization layout, required operator versions and device capabilities. Record the selected implementation in the plan. Allow an explicit selection when multiple installed adapters match.
- **Model and operator plugins** own checkpoint interpretation, the forward pass, preprocessing and state layout. A chat plugin applies the checkpoint's template to structured messages. A speech or embedding plugin uses its own processor. Full-attention KV pages and recurrent states follow their respective layer layouts. Model names stay in plugins and fixtures.
- **Device plugins** discover queues and physical memory, probe available capacity and confirm allocations. **The scheduler** admits instances serially at startup or on demand. Size fixed reservations for the configured batch and input limits using weights, activations, workspace, KV or recurrent state, captured graphs and allocator overhead. Charge shared NPU memory to its reported physical domain. Insufficient capacity rejects the new instance before it becomes ready.
- **Instance workers** load the selected implementation in a separate process. A worker owns its session state and graph handles. For autoregressive models, expose prefill chunks and decode steps so the scheduler can batch, cancel and yield. SDK and service requests use the same execution plan and lifecycle.

## Delivery order

| Milestone | Implementation | Exit criterion |
| --- | --- | --- |
| 1. Python-free native deployment | Close the catalog, package selection and live device-probe dependencies on the edge host. Start with the existing small Intel NPU graph and one small native GPU package. BGE embeddings are the proposed GPU fixture. | On a clean offline host without Python, PyTorch or Transformers, select each compatible local model, check device capacity, start, infer and unload through both SDK and service. Verify reference outputs, release of the reservation and startup refusal when capacity is insufficient. Record installation size excluding weights, worker RSS and cold-start time. |
| 2. Optional Transformers worker | Load an explicitly selected local checkpoint and processor in a package-owned Python environment. Start with the Qwen3.5-0.8B text task. Bind forward calls and cache lifetime to MuxRT steps. | Compare with direct Transformers on identical tokenized inputs. Exercise concurrent sessions, cancellation and fixed-quota warmup. A missing Python dependency produces a worker-specific diagnostic, and a running native peer continues to serve requests. |
| 3. Custom packages | Exercise both authoring paths against the same deployment flow. Reuse the external pruned W8 release as the Python case and an independently built native worker as the compiled case. | Both run through SDK and service without model-specific changes to the core. For W8, replay the saved generated tokens and top-k measurements. Run the established ASR, embedding, decision and generation fixtures to detect regressions. |
| 4. Optional kernel and engine comparison | Add one version-pinned sgl-kernel binding to the external Transformers model plugin. Validate device, dtype, tensor layout and temporary buffer costs. | Compare the plain and optimized worker on the same checkpoint. Enable the optimization by default only for target combinations with acceptable numerical error and a reproducible performance benefit. |

The first iteration targets small models on pure GPU and pure NPU. A model needs an independently compatible target for each device it claims. CPU, mixed placement and other devices keep their extension interfaces. Existing engines remain external comparison tools. Further architecture adapters, a 27B run and learned speculative decoding are outside this iteration.

## Performance acceptance

Use the frozen multi-domain benchmark inputs. Run engines and models serially on the same device, with batch sizes 1, 4, 8 and 16 wherever the declared limits permit. Record rejected configurations separately. Hold the checkpoint, precision, chat template, input/output lengths and memory ceiling constant. For the text trial, measure direct Transformers, the same forward under MuxRT, MuxRT with sgl-kernel and standalone SGLang. The first pair measures MuxRT overhead. The second pair measures the operator's effect. Standalone SGLang establishes the end-to-end comparison.

Separate first installation, cold start and warm execution. Record prefill and decode tokens/s, first-token latency, P95 request latency, peak device memory and correctness. For non-text tasks use task-specific outputs and latency. Publish repeated runs and their spread. Treat parity with the original engine as a measurement goal for each supported workload. A matching short generation or a faster microbenchmark cannot establish it.
