# Lightweight model deployment plan

The primary workload is a hardware-optimized model. A separate framework evaluates variants on real hardware and publishes a release containing the architecture implementation, matching weights and operators. MuxRT consumes this release through its existing package and worker interfaces. A user can also supply the same package locally.

## Resolution at model startup

1. Read the logical model and revision policy, task, configured package source, device and operating limits. Probe the hardware and available physical memory domains. Users may pin a local release or choose automatic resolution.
2. For automatic resolution, consider verified cached releases and the configured cloud index when online. Match the model and task, target hardware, driver/runtime ABI, operator requirements and configured batch/context bounds. Honor any configured quality floor or version pin before ranking eligible variants. Use the publisher's hardware measurements and local loading cost when choosing among eligible variants. Record the selected release digest and device.
3. Fetch missing objects for that release and verify them before launching the worker. Resolve the architecture implementation, weights and operators together. Offline startup can reuse a complete, eligible cached release. The scheduler checks current capacity and requires the worker's fixed-memory receipt before declaring the instance ready.
4. On a resolution miss, use the fallback only when explicitly enabled for that model and device. Load the corresponding standard checkpoint and processor from the configured source into a separate Transformers worker. Select standalone sgl-kernel or FlashInfer operations only for combinations verified with that model, dtype, layout and device. A device-specific fallback must honor the user's placement. Report the chosen path and reason. A corrupt download, worker crash or temporary capacity shortage has its own diagnostic and does not silently change the model implementation.

The first fallback target is Qwen3.5-0.8B text generation on CUDA. Publish support per tested model revision, task and device. SGLang support identifies candidates for this list. MuxRT retains its own scheduler, batching and cache ownership on both paths. The default installation stays lightweight and the optional worker declares its Python, PyTorch, Transformers and kernel dependencies.

## What exists today

The package ABI already supports a compiled executable and a Python worker. The Rust scheduler and both public execution paths share resource accounting. The external Qwen worker uses its own text forward and a Transformers tokenizer. The 4B pruned W8 package, four small GPU tasks and Intel NPU fixed allocations have regression evidence. The native indexed deployment path runs on Rust and device tools. Local directories with a `muxrt_model.json` manifest and exclusively `native_worker` targets use the same Rust resolver, including when mixed with indexed rows. Embedded Python declarations, mixed Python profiles and explicit catalog adapters still use the optional Python catalog path. The installer can already fetch known HTTP(S) objects, verify SHA-256 and reuse its local cache. Startup now resolves a trusted HTTP index, reuses complete cached variants, and can choose a separately prepared Transformers package. CUDA replay covers an optimized 4B package and the 0.8B fallback. The native resolver and Intel NPU cloud path have hardware acceptance. Throughput qualification remains open. [Deployment guide](cloud-releases.md) · [Release installer](../src/platform/crates/host/src/install.rs) [Package loader](../src/platform/python/runtime/model_package.py) · [Native worker example](../src/products/muxrt/examples/native_projection) · [Acceptance records](acceptance.md)

A separate experiment loaded local Qwen3.5-0.8B weights with Transformers 5.3.0 and replaced the activation in 24 MLP layers with SGLang's standalone SiLU-and-multiply kernel. Four greedy tokens matched on one prompt. The maximum first-position logit difference was 0.171875 in BF16. That experiment ran outside the MuxRT scheduler. The earlier MuxRT worker experiment exercised individual operators. Throughput and fixed-memory behavior of the combined path still need measurement. [Operator probe](upstream-model-compatibility.md)

## Execution plan selection in the native host

| Decision | Owner | Current inputs and limits |
| --- | --- | --- |
| Choose a target | [Package resolver](../src/platform/crates/host/src/deployment/selection.rs) | Match capabilities, policy and fixed peak for the requested sessions. Rank survivors by declared step time, missing bytes, publisher order and ID. |
| Spend spare memory | [Resident layout resolver](../src/platform/crates/host/src/deployment/residency.rs) | Protect all base peaks in a pool. Compare measured layout combinations or fall back to rounds using device features, live free memory and outstanding grants. Optional [local calibration](first-chat.md#optional-layout-calibration) filters measured upgrades before allocation. Layout IDs are opaque to the host. |
| Admit the worker | [Launch coordinator](../src/platform/crates/host/src/launch.rs) | Lock physical domains and recheck budgets and current availability. An earlier successful resolution cannot guarantee admission. |
| Choose kernel geometry | [CUDA device operators](../src/plugins/devices/cuda/native/include/muxrt/paged_attention.cuh) | The grouped attention plan inspects SM count and compiled kernel occupancy at setup. Other kernels and model plugins own their own choices. |

The [joint selector](../src/platform/crates/host/src/deployment/selection/joint.rs)
combines eligible base targets before considering optional resident layouts.
It returns immediately if the independent winners fit. Otherwise it retains
partial assignments in rank order, dropping any assignment when an earlier
one uses no more memory in every physical domain. Future rows can make the
same choices from that earlier assignment. This search can grow with the
number of distinct memory and latency tradeoffs. It runs once at resolution.

The resolver first minimizes the number of missing latency estimates, then
total declared step time, then total missing artifact bytes counted per plan.
Ties follow the original candidate order in deployment order. These estimates
weight each deployment row equally. A single step estimate cannot distinguish
prefill-heavy and decode-heavy traffic.

## Module responsibilities

- **Package loading** owns cloud candidate selection, cache lookup, explicit local packages and the fallback decision before constructing an execution plan. Reuse the existing manifest, revision and worker ABI. Match declared task and architecture, then check tensor shapes, quantization layout, required operator versions and device capabilities. Record the selected implementation in the plan. Allow an explicit selection when multiple installed adapters match.
- **Model and operator plugins** own checkpoint interpretation, the forward pass, preprocessing and state layout. A chat plugin applies the checkpoint's template to structured messages. A speech or embedding plugin uses its own processor. Full-attention KV pages and recurrent states follow their respective layer layouts. Model names stay in plugins and fixtures.
- **Device plugins** discover queues and physical memory, probe available capacity and confirm allocations. **The scheduler** admits instances serially at startup or on demand. Size fixed reservations for the configured batch and input limits using weights, activations, workspace, KV or recurrent state, captured graphs and allocator overhead. Charge shared NPU memory to its reported physical domain. Insufficient capacity rejects the new instance before it becomes ready.
- **Instance workers** load the selected implementation in a separate process. A worker owns its session state and graph handles. For autoregressive models, expose prefill chunks and decode steps so the scheduler can batch, cancel and yield. SDK and service requests use the same execution plan and lifecycle.

## Delivery order

The [first-release pull request plan](archive/first-release-pr-plan.md) defines the next merge sequence, module ownership and hardware acceptance for local packages, scheduling and throughput.

| Milestone | Implementation | Exit criterion |
| --- | --- | --- |
| 1. Resolve and install an optimized release | Agree on versioned index metadata with the optimizer. Implement hardware and policy selection in package loading and reuse the existing digest-addressed installer. Exercise a user-supplied package and a remotely published release through the same path. | Publish two variants of the same model. The host selects the compatible variant, verifies its three components, runs it and repeats offline from cache. A missing or mismatched component cannot produce a mixed release. Replay the external pruned W8 reference. |
| 2. Python-free edge execution | Close the catalog and live device-probe dependencies on the edge host. Use one small native GPU package and the existing Intel NPU graph. | In a clean environment without Python, PyTorch or Transformers, run the selected native releases through SDK and service. Verify outputs, fixed allocations, insufficient-capacity rejection and unload. Record installation size excluding weights, worker RSS and cold-start time. |
| 3. Conditional Transformers fallback | Start with Qwen3.5-0.8B, local standard weights, its chat template and a plain Transformers forward. Bind cache lifetime and steps to MuxRT. | Exercise a package hit with fallback enabled, a miss with fallback enabled, and a miss with it disabled. Compare the fallback with direct Transformers on identical inputs. Verify placement, cancellation, quota enforcement and continued service from a native peer. |
| 4. Validate one fallback kernel | First test the previously exercised sgl-kernel MLP operation. Consider FlashInfer for a separately justified and tested operation. Keep operator choices inside the model plugin. | Measure logits, generation parity, prefill/decode speed, and workspace at the configured limits against the plain fallback. Enable a binding only for validated combinations. |

The first iteration targets small models on pure GPU and pure NPU. A model needs an independently compatible target for each device it claims. CPU, mixed placement and other devices keep their extension interfaces. Existing engines remain external comparison tools. Further architecture adapters, a 27B run and learned speculative decoding are outside this iteration.

The Rust release selector is available through the CLI, service, catalog tool and direct SDK. A clean GPU/NPU runtime passed cold HTTP installation, fixed admission and disconnected restarts on native executable and compiled-graph packages. The [hardware record](../replays/evidence/native-cloud-deployment.json) distinguishes logical grants, physical backing and worker RSS.

## Performance acceptance

Use the frozen multi-domain benchmark inputs. Run engines and models serially on the same device, with batch sizes 1, 4, 8 and 16 wherever the declared limits permit. Record rejected configurations separately. Hold the checkpoint, precision, chat template, input/output lengths and memory ceiling constant. For the text trial, measure direct Transformers, the same forward under MuxRT, MuxRT with sgl-kernel and standalone SGLang. The first pair measures MuxRT overhead. The second pair measures the operator's effect. Standalone SGLang establishes the end-to-end comparison.

Separate first installation, cold start and warm execution. Record prefill and decode tokens/s, first-token latency, P95 request latency, peak device memory and correctness. For non-text tasks use task-specific outputs and latency. Publish repeated runs and their spread. Treat parity with the original engine as a measurement goal for each supported workload. A matching short generation or a faster microbenchmark cannot establish it.
