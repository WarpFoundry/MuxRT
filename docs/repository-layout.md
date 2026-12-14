# Repository layout

All core code lives under `src/`, one directory per layer. Automated tests, hardware replays and docs sit beside it at the top level.

```
src/
  platform/   crates/  python/{runtime,plugin_sdk}  native/include
  plugins/    devices/  llm/  common/  protocols/
  products/   muxrt/{composition.json, Cargo.toml, src, tools, examples, tests}
tests/        boundaries, scheduler, runtime, plugins, harness, fixtures   (python3 -m tests)
replays/      integration, plugins, runtime, scheduler, benchmarks, evidence
docs/
```

| Directory | What lives here |
| --- | --- |
| [src/platform/crates](../src/platform/crates) | Rust workspace members. Instance batch selection is in [instance-batch](../src/platform/crates/instance-batch), global scheduling is in [dispatch](../src/platform/crates/dispatch), the CLI and SDK internals in [host](../src/platform/crates/host), the shared protocol in [contracts](../src/platform/crates/contracts), and host checkpoint storage in [host-state](../src/platform/crates/host-state). |
| [src/platform/python/runtime](../src/platform/python/runtime) | Shared Python worker protocol, model package loading, session state, and cache management. |
| [src/platform/python/runtime/planning](../src/platform/python/runtime/planning) | The local catalog reads the release, checks plugin declarations and constructs device plans here. The worker imports the selected code and owns the live runner in [activation.py](../src/platform/python/runtime/activation.py). |
| [src/platform/native/include](../src/platform/native/include) | The vendor-neutral C++ SDK headers for native model workers. Device-specific native code lives in its plugin unit, such as the [Intel NPU graph worker](../src/plugins/devices/intel_npu/native/intel_npu.cpp) and the [CUDA fixed-pool adapter](../src/plugins/devices/cuda/native/include/muxrt/cuda_fixed_pool.hpp). |
| [src/plugins](../src/plugins) | Plugin units grouped by what they serve: [devices](../src/plugins/devices); LLM-only [native execution](../src/plugins/llm/execution), [speculative decoding](../src/plugins/llm/decoding) and [operators](../src/plugins/llm/operators); model-type-neutral [task runners](../src/plugins/common/tasks), [memory extensions](../src/plugins/common/memory) and [result encoding](../src/plugins/common/transport); and [HTTP protocols](../src/plugins/protocols). |
| [src/products/muxrt](../src/products/muxrt) | The MuxRT distribution: the plugin [composition](../src/products/muxrt/composition.json), the `muxrt` crate that installs the built-in devices and registers the adapter tools, the binaries, the Python [tools](../src/products/muxrt/tools) (catalog generation, publication, HTTP gateway, build utilities), runnable [examples](../src/products/muxrt/examples) and the SDK integration tests. |
| [tests](../tests) | Automated Python tests that run on a bare checkout: [boundaries](../tests/boundaries), scheduler, runtime and plugins. [harness](../tests/harness) holds the shared service and device drivers that replays reuse, and [fixtures](../tests/fixtures) holds shared inputs, including the [linear demo package](../tests/fixtures/linear) used by platform and product tests. Rust unit and integration tests live with their crates. |
| [replays](../replays) | Trials that need a GPU or NPU, downloaded checkpoints, a built binary or long wall-clock time: end-to-end integration replays, subsystem trials, [benchmarks](../replays/benchmarks) and the recorded [evidence](../replays/evidence) that docs cite. Nothing in `tests/` imports from here. See [replays/README.md](../replays/README.md). |
| [docs](.) | Deployment guides, architecture, and verification records. |

## Three layers

The repository is split into a platform, the plugins that run on it and the product that ships them. Dependencies point one way only: the product may use plugins and the platform, plugins may use only the platform's plugin interface, and the platform names no plugin and no vendor.

| Layer | Contents | May depend on | Must not |
| --- | --- | --- | --- |
| Platform | Rust crates [plugin-core](../src/platform/crates/plugin-core), [contracts](../src/platform/crates/contracts), [host-state](../src/platform/crates/host-state), [instance-batch](../src/platform/crates/instance-batch), [dispatch](../src/platform/crates/dispatch), [device-api](../src/platform/crates/device-api) and the host runtime [muxrt-host](../src/platform/crates/host). Python [runtime](../src/platform/python/runtime) and [plugin_sdk](../src/platform/python/plugin_sdk). Native SDK headers in [src/platform/native/include](../src/platform/native/include). | Other platform crates and modules. | Import or link a plugin, scan the plugin tree, or name a device vendor. The frozen ABI 1 compatibility tables and `runtime.*` re-export modules are the only listed exceptions. |
| Plugins | Every unit under [src/plugins](../src/plugins) that has a `muxrt-plugin.json` manifest. The manifest's `model_types` names the model types the unit serves, or `["*"]` for a unit that serves all of them. Each unit includes its `native` directory and device crates such as [muxrt-device-cuda](../src/plugins/devices/cuda/native) and [muxrt-device-intel-npu](../src/plugins/devices/intel_npu/native). | `plugin_sdk`, the exports of other plugin units that the manifest declares, and platform crates other than `muxrt-host` (today `device-api` and `contracts`). | Import platform internals such as `runtime.*`, link `muxrt-host` or the product, or reach into another unit's private modules. |
| Product | [src/products/muxrt](../src/products/muxrt): the [composition](../src/products/muxrt/composition.json) that lists the shipped plugin units and the model-type vocabulary, the `muxrt` crate with `install_builtin_devices()`, and the binaries. The product [tools](../src/products/muxrt/tools) and [examples](../src/products/muxrt/examples). | Platform and plugins. | Find plugins by walking directories. Tools resolve the composition through the manifests with [composition.py](../src/products/muxrt/tools/composition.py), and `for_model_type` selects the units that serve one model type. |

The platform never chooses a device. An embedder of the Rust SDK depends on the `muxrt` product crate and calls `muxrt::install_builtin_devices()` once before loading a catalog. A different distribution can install another set of providers through `device_api::install`.

Two test suites enforce these rules:

- [tests/boundaries/layers.py](../tests/boundaries/layers.py) checks Python imports, Rust crate dependencies and layer membership, vendor names in platform code, native file placement, product tool lookups and model types. Every model type in the vocabulary must compose at least one device unit and one HTTP protocol unit. It has an empty [allowlist](../tests/boundaries/allowlist.txt) that may only shrink. Run it with `python3 -m unittest tests.boundaries.layers`.
- [src/products/muxrt/tests/plugin_manifests.rs](../src/products/muxrt/tests/plugin_manifests.rs) validates every manifest, the declared imports and exports, the native paths, the composition and that every declared model type is in the product vocabulary.

Python code is imported from two roots: `src/platform/python` (for `runtime.*` and `plugin_sdk`) and `src` (for `plugins.*`). The platform never names a product path. The product registers its tool directory at startup through `muxrt_host::install_adapter_tools` (`MUXRT_CATALOG_TOOL` overrides it), and the platform finds its own Python runtime by locating `src/platform/python/runtime`. Model types are declared in manifests instead of becoming directories; the platform validates only the field's shape and never interprets a model type.

## Execution layers

| Layer | Owns | Boundary |
| --- | --- | --- |
| Access and deployment | The SDK and service entry points accept model, device and profile preferences. Both pass the deployment through the same resolution rules. | Both entry points use the same [plan contract](../src/platform/crates/contracts/src/plan_validation.rs). A model package can keep a fused pipeline opaque or declare individual [stage slots](../src/platform/crates/contracts/src/stage_composition.rs). |
| Machine control | The [resolver](../src/platform/crates/host/src/deployment/selection.rs) selects compatible releases, queues and stage bindings. The [dispatcher](../src/platform/crates/dispatch/src/queue.rs) owns the request queue, deadline policy, routing and grant accounting across instances. | Commands and progress name work and resource domains. The dispatcher can schedule the next turn at an execution boundary without importing model code. |
| Instance execution | The [executor](../src/platform/crates/host/src/worker.rs) owns the worker connection. The [Python activator](../src/platform/python/runtime/activation.py) checks the resolved bindings before the runner serves its first request. Native model packages can implement the same worker protocol directly. | The worker owns live sessions and device allocations. It confirms backing and completed work to the host. A replacement has its own connection and grant lifetime. |
| Model and device implementations | The model package defines its task stages, weights, operators and safe yield points. Device providers identify compute queues and physical memory domains. | A decoding implementation can bind to a compatible text stage in a speech or multimodal package. Its verifier, draft state and row selections stay in the worker. A denoising stage can advance a whole device step under the same scheduler. |

### How a package reaches the device

```mermaid
flowchart TD
    API[Shared service] --> Plan[Resolve deployment and stage contracts]
    SDK[Offline SDK] --> Plan
    ABI[Python plugin declarations] -.-> Plan
    ABI -.-> Worker
    Store[Release store] -->|Cold release availability| Control
    Plan -->|Service plan| Control[Machine admission and dispatch]
    Plan -->|Standalone plan| Instance[Instance executor]
    Control -->|Grant and scheduled turn| Instance
    Instance -->|Load plan and check readiness| Worker[Model worker]
    Worker -->|Direct call| Fused[Opaque package implementation]
    Worker -->|Bind once at startup| Stage[Package-selected stage implementations]
    Fused --> Device[Device operations]
    Stage --> Device
    Worker -->|Progress or resource receipt| Instance
    Instance -->|Service event| Control
```

| Extension | Where the implementation belongs | What the host sees |
| --- | --- | --- |
| New task or model architecture | Model package with its own inputs, work units, weights, and safe yield points | Task name, deployment constraints and completed work |
| Alternate kernel, attention layout, or speculative decoder | An internal package call, or a provider for a stage slot the package exposes | For exposed slots, a compatible contract and a confirmed provider ID |
| New device | Device discovery, worker launch binding and device-specific execution or memory hooks | Compute queues, physical memory domains and confirmed resource grants |
| New machine scheduling policy | The dispatcher, using admitted plans, priorities and observed costs | Turn selection across runnable instances |

The diagram shows two ways to enter the same instance protocol. A shared service arbitrates among resident models. A standalone SDK instance runs its selected plan directly. In either case the worker calls bound operators locally. A model can expose one stage and keep the rest of its pipeline fused. [Stage contracts](../src/platform/crates/contracts/src/stage_composition.rs) · [Installed and release-local providers](../src/platform/python/runtime/release_modules.py) · [Activation tests](../tests/plugins/stage_entrypoints.py)

### Inspecting a loaded deployment

| Question | Source of truth |
| --- | --- |
| Which release or device did the user request? | The deployment declaration, including its fallback policy. |
| Which implementation and input shapes can clients select? | The service's `models` query describes each compatible executable plan, including its selected stage bindings, optional result encoder and current input workspace tiers. Device health controls which plans appear. |
| What did this process actually load? | The `instances` query reports the worker's confirmed bindings, readiness checks and backing receipt for the current activation. An opaque worker can report its own diagnostics. |
| What capacity is still available to another model? | The dispatcher's `resources` query shows reservations by physical domain and owner. A fixed grant already includes the worker's private workspace. |

The [model directory](../src/platform/crates/host/src/service/model_directory.rs) reads calibrated worker budgets when describing a plan. The [activation path](../src/platform/crates/host/src/worker/activation.rs) checks the worker's confirmations before publishing the load report. The same activation code serves the offline SDK and the shared service.

### Scheduling different model families

A stage slot identifies where the package can substitute an implementation. A scheduling boundary identifies where the worker can yield the device and report committed work. A single GPU turn can call several bound stages. Operators and intermediate tensors stay in the worker across those calls.

| Executable package | Package-owned work | Machine-wide decision |
| --- | --- | --- |
| Autoregressive generation | Select the target and optional draft stages, verify proposals, and commit the accepted tokens and model state. | Admit sessions against the model's grant and group compatible rows at advertised step boundaries. |
| Streaming speech | Encode audio and advance the decoder. Confirm the accepted input sequence and retain the stream state. | Route the next chunk to its owner and schedule it against other runnable work using its deadline. |
| Diffusion | Advance the denoiser and keep the latent on the device. | Between reported steps, choose whether to resume denoising or dispatch another model. |
| Multimodal | Select compatible vision, audio and text implementations. The package controls modality order and shared state. | Dispatch the instance using its declared resources and reported progress. |
| Opaque optimized release | Load the matching code, weights and operators together. The package may expose one indivisible forward. | Reserve the fixed resources and dispatch the whole call. An indivisible turn places a lower bound on how soon a competing request can run. |

Continuous batching has responsibilities on both sides. The dispatcher picks compatible requests under the time and memory budget. The model's batch implementation owns row layout and the actual forward. Token verification, KV paging and prefix reuse belong to implementations with the corresponding state semantics. An ASR text decoder can reuse such an implementation when its stage contract matches. Its audio encoder has its own contract. [Batch admission](../src/platform/crates/dispatch/src/queue/batching.rs) · [Stage compatibility](../src/platform/crates/contracts/src/stage_composition.rs) · [Cooperative execution](../src/platform/python/runtime/cooperation.py)

A socket append has two owners. The access layer validates its sequence number and end flag, then moves the parsed package payload into the scheduling event. The scheduler owns the ordered input boundary. The selected release interprets the payload. A new tensor, audio or multimodal input format can follow this path without adding a parser to machine control. [Socket ingress](../src/platform/crates/host/src/service/transport.rs) · [Input boundaries](../src/platform/crates/dispatch/src/queue/inputs.rs)

When an optimized release is unavailable, fallback resolution filters candidate targets by readiness, profile, features and stage contracts. A target with device-specific options asks for its binding hook at that point. An opaque target can start through the service or the SDK even when a different candidate's binding hook fails. [Fallback bridge](../src/products/muxrt/tools/bind_target.py) · [Execution regression](../tests/plugins/local_stage_placement.py)

During local catalog construction, explicit device IDs and device-class filters restrict the queues passed to package planning and device-owned model resolvers. Discovery still returns the full inventory so selected queues can refer to shared physical memory. Only an eligible queue can invoke its package binding hook. [Catalog construction](../src/products/muxrt/tools/catalog.py) · [Device plugin regression](../tests/plugins/device_plugins.py)

The [device binding module](../src/platform/python/runtime/planning/device_binding.py) translates the selected provider’s package hook into worker launch options, input constraints and batch residency requirements. The [worker launch resolver](../src/platform/python/runtime/planning/worker_launch.py) combines provider arguments with the selected native executable, Python ABI script or package factory. The target planner owns the resulting plan, including its resources and stage declarations. Model code runs in the selected worker after admission. [Device binding regression](../tests/plugins/local_stage_placement.py)

During startup, the host sends the resolved bindings, checks the selected plugins with package-supplied inputs, and obtains the fixed backing receipt from the device provider. The service and offline SDK use the same [instance activation path](../src/platform/crates/host/src/worker/activation.rs). The worker owns the loaded implementations and their device state. A provider can reuse its backing receipt across checks without carrying an earlier runner’s boundary into a new activation. [Worker activation](../src/platform/python/runtime/activation.py) · [Reload regression](../tests/runtime/activation_reload.py)

The resolved plan belongs to the host. A model factory receives a private configuration that it may consume while constructing the runner. The worker gives the binding hook a fresh copy of the selected stage IDs and compares its acknowledgement with the resolved plan. Both managed packages and package-owned Python workers bind declared readiness callbacks before publishing a new activation. An unsuccessful replacement leaves the previous runner and its bound callbacks in service. Factories, adapters and stage hooks run during activation. On each inference turn, the package calls its bound implementations in process and reports progress at its own safe points. [Activation and binding](../src/platform/python/runtime/activation.py) · [Configuration ownership tests](../tests/plugins/task_runner.py)

The dispatcher indexes explicit plan IDs when it validates the catalog. A pinned
request uses that index during admission and routing, then checks the selected
plan's task, input constraints, device health and memory budget. The shared
service samples the release store for matching cold plans. A warm request
uses the resident worker, and a replacement checks the store again at startup. [Plan lookup](../src/platform/crates/dispatch/src/queue/routing.rs)

A new model family supplies its stage sequence through the model package. An existing family with a different kernel or decoder can select a new stage provider under the same contract. A new device implements discovery and execution in the device layer. An independently loaded SDK instance uses the execution and implementation layers directly, while the shared service adds machine-wide scheduling.

Run everything from the repository root. `cargo test --workspace --locked` runs the Rust tests. `python3 -m tests` runs every automated Python module in its own interpreter. Modules that drive the host binary or SDK examples need `cargo build --workspace --all-targets --locked` first; the runner uses that debug build unless given `--profile release`, and `tests/harness/binaries.py` resolves every path from that profile and `CARGO_TARGET_DIR`. A module that lacks an optional dependency is reported as skipped. Run a single module by name (`python3 -m tests.scheduler.arrival_yield target/debug/muxrt`; outside the runner modules default to the release build, or set `MUXRT_PROFILE=debug`) and a replay the same way (`python3 -m replays.integration.four_gpu_tasks --help`).

Downstream Rust path dependencies should point to `src/platform/crates/host`; native builds should use `-Isrc/platform/native/include`, plus a device plugin's `native/include` when they use its adapter. `src/platform/native/include/muxrt/cuda_fixed_pool.hpp` forwards to the CUDA plugin for older builds.

The instance worker resolves its device memory hooks on the first pool or profiling command. The host owns admission and fixed leases. The selected device module owns the process allocator, measurements and backing receipt. Model stages keep their existing direct calls inside the worker. [Worker binding](../src/platform/python/runtime/worker_memory.py) · [CUDA implementation](../src/plugins/devices/cuda/device_plugin.py) · [Provider contract](interfaces.md#worker-local-memory-providers)
