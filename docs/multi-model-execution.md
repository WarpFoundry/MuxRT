# Multi-model execution and scheduling plan

MuxRT has four execution layers and ten functional responsibilities. Deployment intent, the resolved plan and the live worker have separate lifetimes. Implemented ownership boundaries and their qualification entry points are described below.

## Ownership across the four layers

Maka separates composition input, resolved bindings and live activations in its plugin core. MuxRT applies that distinction across its existing four layers. A user's deployment selects a model and placement. Resolution pins a release, capabilities and device. Activation belongs to one worker process with its own channel and resource grant. A deployment can outlive several releases, and one plan can outlive several workers.

| Product layer | State and authority | Boundary used by the next component |
| --- | --- | --- |
| Access | CLI, SDK and service accept the deployment and request. HTTP adapters translate their protocols. The SDK can drive an instance directly. | Model ID, task, input and placement constraints. The service and SDK share the [deployment loader](../src/platform/crates/host/src/deployment.rs). |
| Machine control | The resolver selects the package revision, device, profile and stage providers. Admission owns the resource ledger. Instance management acquires the grant, starts the worker and observes its retirement. | A checked plan and fixed per-domain grant at launch. A dispatch names an eligible instance and its work budget. [Selection](../src/platform/crates/host/src/deployment/selection.rs) · [Admission](../src/platform/crates/dispatch/src/queue/admission.rs) · [Launch leases](../src/platform/crates/host/src/launch_leases.rs) |
| Instance execution | The executor owns one live worker channel. Activation confirms its bindings and startup probes. The worker session table owns the lifetime of each open state. The model runner owns its contents and decides when a turn can yield. Cache and placement components account for logical state and physical copies. | The host verifies the load receipt against its selection. Session steps use the activated runner and the same worker channel. An OS exit record belongs to the child that was reaped. [Host check](../src/platform/crates/host/src/worker.rs) · [Python activation](../src/platform/python/runtime/activation.py) · [Session ownership](../src/platform/python/runtime/worker_sessions.py) |
| Model and device implementations | Packages supply architecture, weights, operators and available slots. Device providers interpret their target formats. Task and speculative decoding plugins implement the operations the package exposes. | Model-owned code chooses when a forward, accepted token block, encoder group or denoising step is complete. Internal kernels and graphs stay local to the instance. [Stage contracts](../src/platform/crates/contracts/src/stage_composition.rs) · [Device providers](../src/platform/crates/host/src/deployment/devices/mod.rs) · [Package examples](../src/products/muxrt/examples) |

A machine-level yield request can interrupt stages that reuse device storage. The package declares which forward can pause and chooses its buffer provider when the plan binds. The activation owns one handle per shared buffer. Each suspended session owns its reserved scratch, and the device implementation orders copies and graph replays. The dispatcher observes committed progress and charged bytes. Opaque releases and workers on other devices continue using their own storage contracts. [Buffer handoff contract](model-packages.md#retaining-a-device-buffer-across-a-yield)

For resumed steps, the instance can report a compatibility key and an optional [next-step work limit](model-packages.md). The [machine queue adapter](../src/platform/crates/dispatch/src/queue/batching/candidates.rs) exposes eligible rows for one task, priority and plan. The [instance selector](../src/platform/crates/instance-batch/src/lib.rs) runs in the host process and needs only an immutable ticket and offer per row. It chooses compatible rows in ticket order within the worker’s work limit. Machine control still owns the queue, checks time and memory for candidate prefixes, then reserves only the selected rows. The worker defines the work unit and does not reserve global capacity.

A worker batch has one completion boundary. The Python session table closes completed or rejected rows before asking model hooks for the survivors’ next workspace estimates. In machine control, batch selection reserves a turn. Receipt handling applies each result, then wakes peers once if a session released capacity. A streaming input boundary returns a reply while keeping its session and quota. Model packages can implement either a single indivisible call or cooperative steps under this protocol. [Batch selection](../src/platform/crates/dispatch/src/queue/batching.rs) · [Receipt handling](../src/platform/crates/dispatch/src/queue/receipts/batch.rs) · [Worker session table](../src/platform/python/runtime/worker_sessions.py)

When an urgent request has several compatible routes, the dispatcher asks which busy device can hand off at a safe boundary. A stateless worker's HELLO or a package runner's LOAD can establish that opening requests use terminal inference. Opening batches also produce terminal rows. Neither command can hand the device back with an unfinished result. A loaded cooperative instance takes precedence over an instance still starting. If startup is the only possible route, the service can arm its first turn and revisit the choice when the worker confirms its mode. Cancellation keeps its own notification path. [Route selection](../src/platform/crates/dispatch/src/queue/turn_routes.rs) · [Instance hint](../src/platform/crates/host/src/service/yield_hint.rs)

When several candidate owners are starting, the service receives their LOAD confirmations independently of the original request arrival. It rechecks pending handoffs on that event. Until a route is confirmed, the dispatcher signals only occupants shared by every viable tentative route. This preserves early notification for a sole route and lets an unrelated, later-starting worker run its full turn after a peer has served the urgent request. Cancellation still signals the request's own actor directly. Standalone dispatchers that use the arrival-only selection API retain the preferred route immediately because their caller may never publish a LOAD receipt.

The stage contract and its implementation have separate owners. The resolver checks each required capability against the proposed provider. On Python targets, the worker resolves selected callables from the verified release or its installed environment and passes them to the factory by stage and slot. Packages sharing an installed implementation retain separate activation state and grants. Profiling identifies the selected installed module. Native cloud targets declaring a Python result encoder fail selection. The package binds the callables to its resident model and selects its own execution order. The service and SDK check the same binding receipt. An unopened slot adds no per-step dispatch. The DDIM denoiser uses this interface for its CUDA graph and the Omni Thinker uses it for text attention and cooperative turns. [Manifest interface](model-packages.md#release-local-python-stage-implementations) · [Hardware qualification](../replays/evidence/stage-composition/plugin-boundaries/release-entrypoints)

A model package can bind a repeatable step to the installed turn provider during activation. The package owns the step, session state and device completion boundary. The provider can repeat completed work in that phase within the dispatch budget. A resource report, input boundary or phase transition hands control back to the scheduler. A CUDA image denoiser, the text stage of an Omni model and an Intel NPU graph package share this contract. [Turn interface](model-packages.md#repeating-work-inside-one-dispatch) · [Cross-device qualification](../replays/evidence/stage-composition/plugin-boundaries/committed-turns/README.md)

In the Python catalog path the device binder contributes queue constraints and any device-specific resident cost by batch width. The resource planner combines these with the target's workload limits and resolves each budget against the queue's physical memory domains. The resulting plan describes permissible work and its estimated cost. Machine admission owns the live capacity check and the grant. An installed worker plugin can declare its own measurement dependencies so a changed helper invalidates that plan's cached peak. [Resource planner](../src/platform/python/runtime/planning/resources.py) · [Plugin profiling contract](model-packages.md#stage-bindings)

When several local deployment rows refer to the same package directory, the catalog builder reads its manifest and hashes its files once per build. Each placement gets a private copy of the release metadata and independently binds its profile, device and fixed grant. Rebuilding the catalog reads the package again, including changed weights or code. [Release snapshot](../src/platform/python/runtime/planning/release.py) · [Placement regression](../tests/plugins/local_stage_placement.py)

Two plans may select the same release with different profiles or grants. The
artifact manager samples each matching cold release once per submission. A warm
worker owns the release it loaded. Serving that worker needs no filesystem
probe, even if an operator has since detached the installation. An explicit
instance-status query still inspects the store. A replacement worker must
materialize its release again. Queue health and memory admission belong to the
dispatcher, so a change in device readiness cannot establish artifact availability. For an installed
Python stage, the profiling key identifies the selected module and its package
initializers, including code loaded from a ZIP on the worker's import path.
The worker binds that stage at activation and calls it in process.
[Release observations](../src/platform/crates/host/src/install/availability.rs) ·
[Worker code identity](../src/platform/python/runtime/python_identity.py)

Memory backing crosses three ownership boundaries. The model package declares which backing protocols each stage implementation supports. The resolver checks the selected stages against the launch protocol for the physical device. Instance admission owns the grant, and the worker acknowledges its actual backing at startup. This decision happens before model construction and applies to local packages, indexed releases and static catalogs. [Memory protocols](model-packages.md#stage-bindings) · [Deployment validation](../src/platform/crates/contracts/src/plan_validation.rs)

The worker keeps the resolved plan for activation checks. Model and device code receive a private copy at LOAD, so normalizing configuration inside a package cannot change the host's adapter choice, required batch methods or checkpoint contract. A target can acknowledge its selected providers before a decoder warms the target. Subsequent calls use the resident implementations. The same rule applies to the offline SDK and the service. [Worker activation](../src/platform/python/runtime/activation.py) · [SDK and service receipts](../replays/evidence/stage-composition/plugin-boundaries/resolved-workers/README.md#activation-and-instance-ownership)

The catalog planner and worker activation read ABI 1 adapter declarations through the same [plugin contract](../src/platform/python/runtime/plugin_contract.py). Both validate the source, callable name and options before importing package code. The profile identity includes this parser for installed workers, including workers launched from older generated catalogs.

The Python worker has three startup boundaries. Release lookup owns the import namespace, selected stage exports, and package-local or installed adapter entrypoints. The package worker supplies the device context and model factory. Activation attaches the adapters, verifies the binding receipt and checks the resulting runner. Service dispatch and the standalone SDK use the same worker protocol. A model stage can call its selected provider directly after binding. [Release lookup](../src/platform/python/runtime/release_modules.py) · [Package worker](../src/platform/python/runtime/package_worker.py) · [Activation](../src/platform/python/runtime/activation.py)

The service keeps an independent typed copy of the resolved catalog for admission accounting. Model code runs on the instance side of this boundary. For example, a recurrent verifier prepares its invariant device buffers when its slot binds. The scheduler owns grants and receives progress at the existing work boundaries. A staged checkpoint can be resumed by an equivalent replica, or by a different provider when the package declares compatible state. [Controller and worker qualification](../replays/evidence/stage-composition/plugin-boundaries/recurrent-verifier/README.md)

Inside the Python instance, one activation owns the runner, checkpoint codec, plugin warmups, device receipt and resource callbacks. A replacement LOAD requires an empty session table. The instance prepares the complete candidate and encodes its load receipt before publishing it. If a plugin hook or its receipt fails, subsequent requests still use the previous activation. The host retains authority over dispatch and the physical grant. This also lets a package keep its complete forward fused or bind individual stages without changing the scheduler. [Activation replacement regression](../tests/runtime/activation_reload.py)

Worker protocol framing validates each result before writing to the instance channel. A malformed result in a batch fails its own row. For a cooperative turn, the session driver releases that session through its existing callback. The package still owns numerical output and its in-process operator calls. [Worker framing](../src/platform/python/runtime/worker_frames.py) · [UTF-8 session regression](../tests/runtime/worker_text_results.py)

Worker transport is scoped to one activation. A target may name a result encoder
in its manifest. Resolution records the selection, the worker binds the
callable during LOAD, and both service and SDK check its load receipt. Sessions
reuse that callable for inference replies. Model stage contracts and the global
scheduler remain independent of the worker's wire implementation.

A device context can confirm physically backed memory while activating the runner. The instance retains an independent copy of that receipt before passing the context to model code. The deployment and resolved plan carry configuration. A subsequent load obtains its own receipt. [Worker regression](../tests/plugins/task_runner.py)

For an opaque optimized package the plan may bind no stages. For an ASR or Omni package the plan can bind different providers at different stages within the same worker. The scheduler can grant a turn to another model only at a boundary the active package actually returns. A cloud graph with a site-supplied device provider must use that provider's binder both when generating a catalog and when resolving a deployment directly. A subsequent resolution and activation can pick up an updated provider. A live inference session continues with its activated implementation.

At a streaming input boundary the package owns the contents of the partial result. The executor validates the scheduling fields and hands the parsed value to the dispatcher. The dispatcher publishes it immediately or holds it until the requested checkpoint succeeds or fails. Verified export and restore pass the sequence and partial value to the worker for comparison. This contract also applies to packages that return arrays or structured results. [Transport and recovery measurements](../replays/evidence/stage-composition/worker-pipe/partial-outputs/README.md)

### Plugin ownership and lifetime

| Extension | Selection and binding | Owner during inference |
| --- | --- | --- |
| HTTP protocol | The service enables an installed adapter at ingress. | The adapter translates requests and responses. The offline SDK can drive a plan directly. [Protocol adapters](../src/plugins/protocols) |
| Scheduling policy | The service selects a built-in policy at startup. An application embedding the dispatcher can supply its own Rust implementation. | The policy ranks eligible work. The dispatcher owns queue history and admission. The active worker decides when it can yield the device. [Policy interface](../src/platform/crates/dispatch/src/policy.rs) · [Service and library configuration](running-models.md#measured-ordering-for-concurrent-interactive-requests) |
| Device | Host discovery registers compute queues and physical memory domains. The resolver asks the selected provider to bind the target. | Instance code operates the device. Admission owns the fixed grant. [Device providers](../src/plugins/devices) |
| Complete model and runner adapters | The release supplies its factory, weights and operators. It may declare a task runner or speculative decoder. | The resident runner executes the package's flow and owns its sessions. An opaque optimized package can expose a single step. [Package loader](../src/platform/python/runtime/package_worker.py) |
| Model stage | The plan matches each requested slot to a provider by contract and placement. The package binds its selected handles at load. | The stage calls its provider locally. Whisper can expose its decoder, Omni can expose separate audio, vision and text stages, and a diffusion package can expose its noise predictor. [Stage contracts](../src/platform/crates/contracts/src/stage_composition.rs) |
| Worker result transport | A Python target can select an installed encoder. Host and worker confirm the selection during load. | One activation owns the callable. Control replies and batch error recovery use the ABI encoder. [Transport contract](model-packages.md#python-worker-result-encoding) |

The scheduler grants time at the boundaries the runner reports. A model family
can define new work units while continuing to use the same placement, admission
and retirement protocols. [Cross-layer qualification](../replays/evidence/stage-composition/activation-boundaries/README.md)

For a local release, placement checks the stage contracts, provider dependencies, memory backing and device before invoking the device binder. The catalog planner then records the selected target's entrypoints and startup probes. A malformed stage contract is reported against its profile so another compatible profile can still be selected. During activation the worker imports the selected implementations and checks the model's binding receipt. During inference a bound prefill provider can keep its layer cursor, hidden tensors and cache on the request. An urgent peer can then run at a returned boundary while the verifier and its graphs stay resident in the original worker. [Stage placement](../src/platform/python/runtime/planning/stage_placement.py) · [Manifest plugin planner](../src/platform/python/runtime/planning/plugins.py) · [Release imports](../src/platform/python/runtime/release_modules.py) · [Worker activation](../src/platform/python/runtime/activation.py)

### Ownership when two models need the same device

1. Access accepts each connection independently. A reusable reader waiting for a socket can accept the next request. A connection waiting for a worker reply keeps its own reply channel.
2. Machine control decides which instance can serve the request. A download in progress cannot make an independent queue immediately usable. A cold fixed instance needs its complete grant in both the ledger and observed memory. The dispatcher rechecks waiting work when release preparation succeeds.
3. Instance execution delivers a yield hint to the worker that owns the active turn. The worker retains its grant and session until it acknowledges completed work. The scheduler can then dispatch the waiting instance.
4. Each model package chooses where it can preserve state and return progress. For example, a release can keep a recurrent prefill residual on the GPU and finish its feed-forward graph when it resumes. The dispatcher handles the same progress protocol for an encoder or a denoiser.

The same fixed reservation also constrains the time budget sent to a running worker. If even one required physical domain lacks capacity after fixed reservations, the scheduler excludes that cold replica when estimating deadlines and sizing turns. An eligible replica on another queue can still serve the foreground request. [GPU and CPU handoff at the capacity boundary](../replays/evidence/stage-composition/owner-routing/fixed-turn-capacity/README.md)

The [service loop](../src/platform/crates/host/src/service/mod.rs) checks each worker receipt against a weak reference to the current actor slot before applying updates. Reusing a plan index creates a fresh slot. A relocation receipt must match both live endpoints. Late events from a replaced worker cannot release its successor’s grant or update its provider state.

A dispatched turn stays with its worker until a completion receipt returns.
Machine control continues tracking its deadline, grant and occupied queues.
Only requests waiting to run participate in dispatch ordering. This lets a
timed audio append use a free GPU while a hard deadline is already executing
on a different device. A queued hard deadline on the same GPU still competes
according to the scheduling policy. [Queue ranking](../src/platform/crates/dispatch/src/queue/routing.rs) ·
[Dispatch regressions](../src/platform/crates/dispatch/tests/admission.rs)

During one admission pass the dispatcher reuses storage for candidate routes. Each request fills it from its own eligible plans. For ordinary requests, the dispatcher first drops routes whose compute queue is occupied and whose release needs no preparation. Pending installations retain their place for fallback selection. Deadline forecasts and traced deadlines keep the full route list. When several routes still compete, the dispatcher evaluates the policy's acquisition and execution cost once per candidate. Equal costs preserve catalog order. The next decision uses current readiness and measurements. A bound turn goes back to its owner. The dispatcher counts ready batch widths when a fresh open competes with other runnable requests. An instance replacement or device change is visible to the next pass. [Admission](../src/platform/crates/dispatch/src/queue/admission.rs) · [Route ranking](../src/platform/crates/dispatch/src/queue/routing.rs)

Batch selection and the worker's single-turn budget are separate decisions. An incompatible deadline on the same device can still shorten a single turn. A trial that deferred the batch deadline forecast reduced host selection cost under load and improved a CUDA denoising workload. All four shared-GPU P95 values rose in the matched crossover, so the default keeps its prior batch selection. [Admission regression](../src/platform/crates/dispatch/tests/admission.rs) · [CUDA and NPU qualification](../replays/evidence/stage-composition/owner-routing/batch-forecasts/README.md)

During deployment resolution the device binder receives private copies of the candidate queue, target and release metadata. It contributes the worker command, options and supported input constraints through its return value. The resolver retains the measured budgets and verified file digests across candidates. [Binder boundary](../src/platform/python/runtime/planning/targets.py) · [Two-device regression](../tests/plugins/local_stage_placement.py) · [Timing and hardware receipts](../replays/evidence/stage-composition/plugin-boundaries/ready-routes/README.md)

A package can also yield after a device forward has completed and its output is safe to keep in a session. The encoder reports completed work at the compute boundary. A later output-delivery turn returns the private result with zero additional encoded rows. The machine controller can schedule a different ready model in between. [BGE implementation and four-model replay](../replays/evidence/stage-composition/plugin-boundaries/embedding-turn-delivery/README.md)

### Adding a model or replacing one stage

| Change | Where it belongs | How to exercise the boundary |
| --- | --- | --- |
| A new architecture, pruned topology or quantized layout | Ship a release with the architecture, matching weights and operators. It may expose a single forward or a runner with its own session state and safe yield points. | Resolve the deployment and submit the same input through the service and SDK. Compare with the release's own output. |
| A different implementation inside a compatible model | Declare the slot, contract, provider and optional startup probe in the release. At load, bind the selected implementation to the stage. A provider used by two slots warms once per worker. | Select each implementation in turn. Check the worker's binding and readiness receipts. An incompatible selection must fail before inference. |
| A different hardware backend | Register its compute queues, physical memory domains and device-specific binder. Ship a compatible release target with its measured resource requirements. | Start under the fixed grant, run the boundary input and unload. Check device activity, output and released resources. |
| A new policy for competing models | Implement it in machine control using queue state, deadlines, available grants and progress at package-defined boundaries. | Replay identical arrival times across task families and check latency, throughput and isolation. |

Paged attention, prefix caching and speculative verification can be selected for a compatible causal text stage, including a text decoder inside a speech pipeline. A denoiser may expose one completed diffusion step. An embedding encoder can expose a group of rows. An opaque release can finish its whole forward in one turn. The model package defines each of these boundaries. Only a worker turn crosses the scheduler interface. [Stage contracts](../src/platform/crates/contracts/src/stage_composition.rs) · [Model package interface](model-packages.md#stage-bindings)

For Python releases, the shared worker resolves model and adapter exports before construction. A package with its own worker can use `stage_loader` to resolve its selected stage exports in the installed release directory. The model owns the order of its audio, image, text or other operations. Activation confirms the bindings, then the worker executes those operations directly. [Python packaging contract](model-packages.md#release-local-python-stage-implementations) · [GPU, NPU, SDK and service qualification](../replays/evidence/stage-composition/plugin-boundaries/worker-activation/README.md)

### From a deployment to a running request

```mermaid
flowchart TD
    subgraph A["Access"]
        API["HTTP adapters / CLI"] --> Service["Local service"]
        SDK["Standalone SDK"]
    end
    subgraph C["Machine control"]
        Resolve["Resolve release, device and stage bindings"]
        Plan["Plan with release identity, bindings and peak profile"]
        Grant["Check headroom and acquire fixed grant"]
        Schedule["Select ready instance and budget"]
    end
    subgraph E["Instance execution"]
        Launch["Start isolated worker and verify load receipt"]
        Run["Activated runner with session state"]
    end
    subgraph I["Model and device implementations"]
        HostDevice["Registered device provider"]
        Package["Release with model code, weights and operators"]
        Task["Optional whole-runner adapters"]
        Stage["Selected stage implementations and kernels"]
    end
    HostDevice -->|queues and target binding| Resolve
    Package -->|capabilities and compatible targets| Resolve
    Service --> Resolve
    SDK --> Resolve
    Resolve --> Plan --> Grant --> Launch
    Package -->|local implementation| Launch
    Task -->|attach during activation| Launch
    Stage -->|bind declared slots during activation| Launch
    Launch -->|ready with confirmed bindings| Run
    Service --> Schedule
    Schedule -->|one granted turn| Run
    SDK -->|direct execution on admitted instance| Run
    Run -->|service progress and resource feedback| Schedule
    Run -->|direct progress or terminal result| SDK
    Run -->|in-process calls for open slots| Stage
```

The service schedules competing requests. The standalone SDK can drive its admitted instance directly. Both use the worker's load receipt. For a one-call package the first command can return the terminal result. A streaming or iterative package returns progress at the boundaries it implements. Stage selection and adapter construction run at load time. The worker calls its selected operators locally during each turn. [Instance commands](../src/platform/crates/host/src/worker/command.rs) · [Adapter composition](../src/platform/python/runtime/activation.py) · [SDK and service regression](../tests/plugins/task_runner.py)

A ready compute queue can host an urgent request only if the next admission fits its physical memory domain. For a cold replica this includes the startup workspace and resident allocation. A warm elastic replica still needs incremental session and turn memory. A warm fixed replica already holds its peak. The interactive scheduler uses the ledger and current headroom when deciding whether the independent route can suppress a cooperative yield. The executor retains the existing worker grant through the handoff. [Dispatch regression](../src/platform/crates/dispatch/tests/admission.rs)

The dispatcher owns each plan's session limit. A bound request occupies a slot through its release or cancellation acknowledgement. A relocation reserves a destination slot while the source session is still live. A cold start therefore accounts for incoming transfers, and a resident also counts its bound sessions. The package's declared batch width determines whether admission needs to look for additional slots after reserving the first row. [Capacity accounting](../src/platform/crates/dispatch/src/queue.rs) · [Batch selection](../src/platform/crates/dispatch/src/queue/batching.rs)

A replica can have a startup reservation while its worker is still loading. When several routes could serve a waiting request, the shared service initially asks only the workers blocking every viable handoff route to yield. As soon as an instance confirms its execution mode, the service asks the dispatcher to reconsider the request. A cooperative worker can then yield at its next package-defined boundary. A dispatcher embedded by an arrival-only caller retains immediate selection. [Route selection](../src/platform/crates/dispatch/src/queue/turn_routes.rs) · [Service event handling](../src/platform/crates/host/src/service/events.rs) · [Concurrent startup replay](../replays/evidence/stage-composition/owner-routing/activation-handoff/README.md)

Inside a Python worker, `runtime.cooperation.yield_channel_attached()` reports at activation whether a dispatcher can send live yield requests. An encoder may use that information to skip host waits whose sole purpose is to poll for a new request. The package still owns the device ordering, snapshots at exposed boundaries, and synchronization required for a final result. The split speech encoder uses identical captured graphs and the same boundary warmup in both modes. [Channel lifecycle](../src/platform/python/runtime/cooperation.py) · [Encoder implementation](../replays/benchmarks/stage_composition/whisper_encoder_turns.py)

A Python runner can combine completed steps of a package-selected phase with
`runtime.cooperation.run_slice`. The package supplies the eligible phase names,
work units and maximum step count. The instance checks its yield hint and time
budget between steps. An input boundary, terminal output, telemetry or announced
phase change returns control to the host. The Omni package enables this for its
text stage while retaining separate audio, vision and prefill turns. ABI 1
speculative decoders retain their existing two-phase policy. [Shared turn primitive](../src/platform/python/runtime/cooperation.py) · [Omni binding](../replays/benchmarks/stage_composition/omni/runner.py) · [Same-device scheduling regression](../tests/scheduler/arrival_yield.py)


A capability provider can require another slot in the same release. The local catalog and native deployment resolver check the selected contracts and placement before worker startup. For example, an embedding package can declare a host input preparation provider that requires an encoder able to consume independent row groups. The instance binds its provider and retains prepared inputs across a scheduler handoff. The global scheduler receives the committed phase and work count. [Contract and compatibility rules](model-packages.md#stage-bindings) · [End-to-end qualification](../replays/evidence/stage-composition/mixed/embedding-row-turns/prepared-inputs/README.md)

When the service loads a deployment, it indexes the release probes by logical model and task. A named request checks the releases for that model. A task-only request checks the releases that advertise the task. This index belongs to the service's immutable deployment catalog. Request input, device readiness, current grants and worker recovery remain live routing checks. The standalone dispatcher can still operate on its own catalog.

### Streaming requests across independent queues

A stream append can carry a response target for the next input boundary. Within the same scheduling cohort, a hard deadline takes precedence when an eligible route uses a compute queue that the stream can also use. A hard deadline queued on a separate device leaves the stream's target in effect. Route selection uses the resolved deployment and current availability, including the target of a pending restore. Logical and physical memory admission still apply when devices share a memory domain. [Dispatcher implementation](../src/platform/crates/dispatch/src/queue/deadlines.rs) · [Queued CPU deadline and concurrent CUDA streams](../replays/evidence/stage-composition/owner-routing/queue-local-streams/README.md)

The worker activation binds the checkpoint staging estimate and the runner's next-workspace estimate. At a safe point or after restore it reports these estimates for that session. A runner can expose its allocator's pool usage through the optional `resident_pool_bytes` hook. A successful progress row can carry an empty telemetry field and still receive its pool receipt. Batches also publish a single instance-level pool receipt. These reports use the existing worker reply. [Worker activation](../src/platform/python/runtime/activation.py) · [Worker memory feedback](../src/platform/python/runtime/worker_memory.py)

## Decisions from the experiments

| Observation on this machine | Design consequence |
| --- | --- |
| On the 8B short panel, full-span official DSpark and MuxRT linear verification delivered 5.44 tokens per round with identical output in 42/42 trials. Measured round time fell from 50.69 to 29.57 ms. The installed tree delivered 5.96 tokens in 30.02 ms. On the long panel a wider tree delivered 104.11 tok/s against 106.30 for the smaller tree. [Short trials](../replays/evidence/speculative-decode/qwen3-8b/short/report.json) and [long trials](../replays/evidence/speculative-decode/qwen3-8b/long/report.json). | Keep a complete forward or verification round inside the worker, with direct access to its graph and state. Select widths using delivered tokens per elapsed millisecond and latency to the next yield. The best short-panel width is a poor universal default. |
| Short and wide prefill slices produced identical generation to the isolated reference. Median foreground decision wait was 29.69 versus 52.59 ms. Background elapsed time was 587.40 versus 564.15 ms. [Prefill slice replay](../replays/evidence/small-gpu/prefill-slice.json). | Expose a short and a throughput-oriented step only where a runner can implement both. The service can spend a little background throughput to recover foreground latency. |
| A historical four-model fixed-session replay missed all ten 250 ms decision deadlines. The shared-session arm also missed all ten. These are outcomes for those arrivals and revisions. [Fixed replay](../replays/evidence/small-gpu/four-model-110s-fixed.json) and [shared replay](../replays/evidence/small-gpu/four-model-110s-shared.json). | Allocation policy alone cannot establish responsiveness. Replay the arrival trace and measure queuing, blocking and execution separately before attributing a miss. |
| A cooperative denoiser fixture executed on CUDA and Intel NPU, preserved session state and rejected an underfunded graph. [Denoiser receipt](../replays/evidence/intel-npu/cooperative-denoiser.json). | Reuse the existing session and device boundaries. A separate pretrained unconditional image package ran its full DDIM schedule on CUDA and shared the device with Whisper. Text-conditioned latent diffusion with a separate final decoder still needs qualification. [Pretrained image and speech replay](../replays/evidence/stage-composition/image-diffusion/README.md). |

## Implemented and measured

Cooperative packages can select a task runner at load time and independently select a decoder. The default one-shot runner retains batching and fixed-memory hooks. Both the service and the standalone Rust SDK exercise package binding. The optional worker timer distinguishes host execution from dispatch round-trip time. [Package contract](model-packages.md) and [worker timing](interfaces.md#worker-execution-timing).

On the RTX 5060 Ti, accounting for the last completed verification round before starting another reduced median decision wait from 43.98 to 14.62 ms during Qwen3-4B XPress generation. Median generator completion increased from 458.88 to 462.63 ms. A separate Qwen3.5-0.8B, Whisper, BGE and decision replay matched all isolated controls. The largest speech chunk lag was 429 ms across six chunks. A subsequent opt-in per-append response target reduced final chunk latency to 110–117 ms in a paired replay while preserving the transcription. [Stream qualification](../replays/benchmarks/decoder_contention/README.md#per-chunk-response-targets). Cross-device routing and overload recovery remain open for this four-model trace. The unconditional DDIM pipeline has a separate GPU qualification with foreground speech. [Reproduction and traces](../replays/benchmarks/decoder_contention/README.md).

## Module boundaries

The service and the standalone SDK share the executor and package contracts. The service arbitrates among applications. The SDK can drive one local instance and still participates in host-wide launch and memory admission.

```mermaid
flowchart TD
    subgraph Access["Access"]
        Service["HTTP / local service"]
        SDK["Offline SDK"]
    end
    subgraph Control["Machine control"]
        Resolve["Resolve deployment, package revision, device and stage bindings"]
        Scheduler["Queues, deadlines and resource ledger"]
        Launch["Launch admission, fixed grant and worker ownership"]
    end
    subgraph Execution["Instance execution"]
        Activate["Load, confirm bindings and verify readiness"]
        Run["Execute a bounded step"]
        State["Session, logical cache and physical placement"]
    end
    subgraph Providers["Model and device implementations"]
        Model["Package runner, model code, weights and operators"]
        Draft["Optional speculative decoder"]
        Device["Device provider, buffers and graphs"]
    end
    Service --> Resolve
    SDK --> Resolve
    Device -. inventory and target binder .-> Resolve
    Resolve -->|selected plan| Launch
    Service --> Scheduler
    Scheduler -->|request instance| Launch
    Launch --> Activate
    Activate -->|ready instance| Run
    Scheduler -->|step budget| Run
    SDK -->|drive admitted instance| Run
    Run --> Model
    Run --> State
    Model -->|optional verification path| Draft
    Model --> Device
    State --> Device
    Run -->|committed progress and safe point| Scheduler
```

| Product module | Owns | Code boundary and planned subdivision |
| --- | --- | --- |
| Global scheduler | Queues, per-device occupied intervals, in-flight grants and request-to-instance bindings | Extend [dispatch](../src/platform/crates/dispatch/src/queue). Routing enumerates compatible plans, admission checks physical resources, reservation commits the chosen grant. |
| Scheduling policy | Choice among feasible instances, batch sizes and step profiles | Extend [policy](../src/platform/crates/dispatch/src/policy.rs) and [deadline prediction](../src/platform/crates/dispatch/src/queue/deadlines.rs). The policy consumes cost and urgency. It never interprets token IDs, audio or latents. |
| Inference executor | Open, advance, cancel and finish operations on one worker | Keep [worker commands](../src/platform/crates/host/src/worker/command.rs) shared with the SDK. Translate service actions in [the scheduled adapter](../src/platform/crates/host/src/worker/scheduled.rs). One dispatch can cover a whole fused step. |
| Model and task plugins | Task order, input preparation, output decoding and model ABI | Split the package adapter from the task runner. Start with one-shot forward and autoregressive generation. Add stream and iterative adapters when backed by a real package. A package can supply its entire runner. |
| Session management | Per-request committed position, pending input, ordering, cancellation and resume | Keep one owner of committed progress. Stream chunks, speculative candidates and denoising iterations become visible at runner-defined boundaries. |
| Placement and transfer | Location, copy lifetime and transfer completion for weights and state | Use [placement](../src/platform/python/runtime/placement.py) with device-specific physical domains. The scheduler counts occupied memory until a release receipt arrives. |
| Runtime cache | Logical ownership, leases, reusable prefix index and eviction eligibility | [Page pools and page tables](../src/platform/python/runtime/cache) own reuse, retirement, budget and revocable quota; each pool reports a `PoolReceipt` of granted, used and revocable MiB. A device supplies only an allocator with completion events, such as the [CUDA allocator](../src/plugins/devices/cuda/kv_pages.py), and plugins reach the pool through `plugin_sdk.cache`. The [shared-page prefix index](../src/platform/python/runtime/cache/prefix_index.py), namespaced by variant and state format, lends its page tables to sessions, leaves partial tails to copy-on-write and sheds least-recently-used entries when the pool runs out; the host tier stays in the [prefix cache](../src/platform/python/runtime/prefix_cache.py). Recurrent state, ASR history and latents can each expose a different layout. |
| Devices and operators | Queues, kernels, device buffers, synchronization and graph instances | Keep [device plugins](../src/plugins/devices) and model-supplied operators. Graphs belong to the worker, device and qualified shape. CUDA and NPU profiles have independent timings and memory footprints. |
| Optional decoding and model extensions | Candidate construction, acceptance instrumentation and optional model-specific state | Keep [decoders](../src/plugins/llm/decoding) separate. Move algorithm-specific verifier discovery behind a target capability adapter. Prompt lookup, MTP and tree-based drafts can reuse verified commit mechanics. |
| Discovery, package resolution and lifecycle | Local/cloud package identity, backend compatibility, startup profiling, readiness, crash recovery | Extend [deployment selection](../src/platform/crates/host/src/deployment/selection.rs) and [profiling](../src/platform/crates/host/src/profile.rs). Keep a worker per model instance. A failed candidate releases its startup reservation and leaves healthy instances serving. |

Access protocols and logs span these owners. Propagate request, session, instance and profile identifiers through the existing [journal](../src/platform/crates/host/src/journal.rs). Publish comparable timings for queue wait, device occupancy, transfer, first output and completion.

## Loading and composition

Resolve one executable package per configured model and compatible device. Prefer the hardware-specific package containing architecture, weights and operators. Allow the configured optional Transformers fallback when a matching optimized package is unavailable. A native package can provide its own operators and runner without loading Python or Transformers. The first release targets one NVIDIA CUDA GPU. Existing NPU and cross-device results document experiments outside the release criteria.

The package declares a task entrypoint, supported input bounds and optional execution profiles. A task label can provide a default adapter. The executable contract and capabilities determine the actual combination. Bind and validate it at worker startup. Keep direct function calls, tensors and kernel sequences inside the worker. The folder for reusable execution adapters is `src/plugins/common/tasks/`. Architecture code, quantization layouts and custom kernels remain distributable in model packages. Add a common adapter after a second compatible implementation demonstrates a shared contract.

| Task or composition | Natural step and owned state | Scheduling decision |
| --- | --- | --- |
| Embedding or one-shot decision | One bounded forward, usually with transient activations | Bucket by compatible shape and profile. Batch small embeddings while their waiting budget permits. Dispatch an urgent decision alone when waiting to fill a batch would consume its slack. |
| Text generation | Prompt slice, then a decode step or verified block. Owns KV or recurrent state and the committed token cursor | Distinguish time to first output from inter-token delay. Use continuous batching only across compatible runnable sessions. Grant a bounded number of rounds. |
| Streaming ASR | Consume the next ordered audio chunk and update encoder state. A decoder may follow | Carry an audio timestamp and latest useful completion time. Track backlog in audio milliseconds. A CTC runner consumes encoder frames. An encoder-decoder package can reuse compatible autoregressive primitives with cross-attention state. |
| Diffusion pipeline | Conditioning, one or more denoising iterations, then final decode. Owns latent, iteration/sampler state and RNG when required | Profile the three stages independently by resolution and shape. Background denoising yields between iterations. Final decode declares its own workspace and uninterrupted duration. |
| User-defined architecture | One complete forward by default, or package-defined resumable steps | Admit using declared resource bounds. A one-shot call occupies the device through completion. Stronger latency commitments require an applicable execution bound. |

Use a cache namespace incorporating model and adapter identity, weight/topology revision, layout, precision and device representation. Include tokenization/position semantics for reusable LLM prefixes. The resource ledger can aggregate bytes across packages while their tensor formats and per-request mutable state remain private.

### Choosing a stage boundary

A stage binding and a scheduler yield serve different purposes. A binding identifies which implementation a package will call. A yield marks a point at which another request can safely use the device. Binding an attention provider at startup can leave an entire verification round inside one worker dispatch. Conversely, a package with a single fixed implementation can expose many denoising steps as yields.

| Decision | Owner | Observable check |
| --- | --- | --- |
| Which component can replace a stage? | The model package declares the slot and its representation. Plan resolution checks the selected provider, device and contract version. | A provider with a different KV representation or verification rule is rejected before inference. [Contract and tests](../src/platform/crates/contracts/src/stage_composition.rs) |
| When may another request run? | The worker reports a safe boundary after committing the package-defined unit. The scheduler grants the next turn using measured duration and pending deadlines. | The Omni Thinker grouped several text steps within a turn and kept its audio and vision stages independently scheduled. [Grouped and single-step replay](../replays/benchmarks/stage_composition/omni/README.md#package-owned-text-scheduling) |
| Who may advance a session or return a grant? | Its live worker instance acknowledges the action. Replacement creates a separate execution owner even when the plan and request ID recur. | A real CUDA worker timed out with a pending reply. Its replacement completed the reused request and returned its grant. [Replacement receipts](../replays/evidence/stage-composition/owner-routing/replacement.json) |

Qualify the model and the machine separately. Verify output and execution cost for the chosen package. Then replay the same mixed arrivals and report foreground tail latency alongside background throughput. The current four-role replay improved active generation and embedding latency while speech and decision P95 increased. Each role had six arrivals per arm. [Inputs, deadlines and timing breakdown](../replays/evidence/stage-composition/owner-routing/generation/grouped-query-verification/staged-mixed-summary.json)

The Whisper encoder crossover measured the cost of an explicit device handoff. With decisions arriving one to eight milliseconds after speech, a package that could yield after encoder layer two completed 28 of 64 decisions inside the handoff. Decision P95 fell from 8.62 to 5.77 ms while speech service P95 moved from 46.81 to 46.99 ms. Treat this as an interactive profile for these arrivals. Qualify co-resident profiles together using fixed package revisions, grants and input arrivals. [Crossover and deployment receipts](../replays/evidence/stage-composition/mixed/encoder-handoff/ingress-replay/README.md)

For an embedding request containing independent texts, the package can expose a yield after a group of rows. Its worker retains completed vectors and preserves input order. A one-row request and a single fused call can still finish in one turn. Smaller groups reduce the longest occupied interval but can add graph launches and increase embedding completion time. Choose the group size using the foreground latency objective and the package's measured batch and shape bounds. [Row ownership, latency and fixed-grant measurements](../replays/evidence/stage-composition/mixed/embedding-row-turns/README.md)

## Shared scheduling contract

A time budget belongs to the next worker turn. When a waiting stream has a response target and its remaining work is unknown, the scheduler can allow zero extra time on an eligible competing queue. The worker still has to reach a committed boundary before the queue is free. For a single turn the smallest allowance is sufficient. Batch construction keeps each peer's identity so it can account for requests joining that batch. A speech package can check the same grant between decoder tokens and a denoiser can check it between complete device steps. [Budget selection](../src/platform/crates/dispatch/src/queue/deadlines.rs) · [Batch construction](../src/platform/crates/dispatch/src/queue/batching.rs) · [Host and device measurements](../replays/evidence/stage-composition/owner-routing/stream-allowance/README.md)

Extend the existing plans, shape observations and worker commands with optional profile information. Existing ABI 1 packages continue through the one-shot or current stepped entrypoints. Names below describe proposed additions to the manifest and worker protocols.

- **At startup** the worker offers supported stage/profile combinations, compatible batch and shape bounds, state layout, fixed memory envelope and legal yield points. Key observations by package digest, operator/decoder version, device and driver, precision, graph shape, maximum context and batch. Under the launch reservation, resample free physical memory, profile cold load and boundary inputs, then reserve the fixed peak before declaring readiness. Serialize competing probes per physical domain, including manual instance starts. An integrated NPU and CPU can consume the same host RAM. Treat a profiled peak as valid within its qualified envelope.
- **Before dispatch** the control plane has queue wait, remaining deadline or stream lag, estimated time to the next yield, effective work per step and compatible batch sizes. Adapt the existing shape and deadline estimators. A measured percentile supports a latency objective. An enforceable hard commitment needs a validated bound. A new or unknown profile stays on the conservative path.
- **At dispatch** filter by deployment, state affinity, device health, fixed grant and available workspace. Estimate completion including the occupied device interval, queue, any startup/transfer and remaining service. Use deadline slack for urgent work and aging or weighted service for eligible background work. Among feasible profiles choose the one with the best measured useful work per device millisecond. Apply any new profile at a legal boundary using resident graphs within the same grant. Device relocation additionally requires compatible state export/import and a net benefit after transfer.
- **After each grant** the worker returns committed progress and units, stage, elapsed time, done/waiting/ready state, and any physical release. A speculative verifier alone owns target-state commit or rollback. Drop tentative branches before advertising progress. Invalidate a profile when the runtime identity changes; avoid switching on a single noisy observation.
- **Under overload** apply backpressure or reject infeasible deadlines, preserve stream order and cancellation, and report the reason. Fixed grants remain private until release. Keep cross-device concurrency for independent work. Permit same-device overlap only where the backend has qualified interference and peak usage.

For example, while background LLM generation runs, a ready embedding batch can wait. An ASR chunk approaches its deadline and a short decision arrives. At the next GPU yield, compare slack including the remaining execution of both requests. Route the decision to a warm NPU replica if permitted, compatible and faster after queueing. Give the GPU to the ASR chunk when another wide decode round would consume its slack. Resume a short verified block while pressure persists, then return to the throughput profile. The scheduler sends a profile and step budget. Every token choice and latent update remains inside its runner.

## Delivery and qualification

The five milestones below cover the incremental redesign of the existing engine. The working estimate is 16 independently reviewable PRs. Each row names its prerequisite PRs and a result reviewers can reproduce. Reassess scope after the first mixed LLM and decision replay and after the first real streaming package. A new native operator, incompatible state layout or failed latency gate may require additional work.

Reuse existing process isolation, launch reservations, the CUDA provider, package loading, continuous batching, session/cache ownership and independent SDK execution. Changes to these paths need evidence of a specific gap. Keep each new scheduling choice opt-in until its mixed-workload gate passes.

| Milestone and PR | Reviewable change | Requires | Exit evidence |
| --- | --- | --- | --- |
| A · 01 Frozen reference | Freeze the existing arrivals, hardware and package identities, isolated outputs and comparison commands. | Existing engine | A repeatable baseline for latency, accuracy, memory and throughput, including cold and warm runs. |
| A · 02 Step timing | Record dispatch, worker start, actual yield, committed units and queue wait under a common request identity. | 01 | Reconcile service and worker intervals on one-shot and iterative requests. Measure instrumentation overhead with tracing off and on. |
| B · 03 Runner contract | Add optional stage, yield and capability declarations with an ABI 1 adapter. | 01 | Old native and Python packages still load from the SDK and shared service. Unsupported combinations fail during binding. |
| B · 04 One-shot path | Use the contract for an embedding and a decision package. Preserve direct forward and existing batching. | 03 | Isolated output parity, compatible and incompatible batch cases, SDK/service overhead against 01. |
| B · 05 Autoregressive path | Adapt prefill, decode and committed session position to the runner contract. | 03 | Token parity for the same backend, cancellation and interleaved sessions with the original cache implementation. |
| B · 06 Decoder boundary | Move DFlash and DSpark target verification and state commit behind optional capabilities. | 05 | Linear and tree replay, rollback, EOS and capacity fallback. Paired performance and quality across short and long panels. |
| C · 07 Profile identity and admission | Bind timing and fixed peak to device, package, operator/decoder, shape and supported concurrency. | 02, 03 | Boundary inputs, changed-profile invalidation, low-memory manual startup and isolation of an already running worker. |
| C · 08 Bounded LLM steps | Expose short and throughput prefill/decode choices where the runner can yield. | 05, 07 | Direct-worker and service measurements of time to yield, useful tokens per millisecond and fixed-grant use. |
| C · 09 Shared-device policy | Choose among feasible profiles using slack, occupied interval and background fairness. | 04, 08 | First decision/LLM mixed replay. Compare foreground deadline misses and background throughput at matched offered load. |
| C · 10 Cross-device routing (deferred) | Retain previous GPU/NPU measurements for reference. | 07, 09 | Outside the first release. |
| D · 11 Streaming ASR | Bind a real streaming package to ordered chunks, partial/final output and measurable audio lag. | 02, 03 | Compare transcription to an isolated run, verify chunk order, cancellation and backlog under concurrent generation. |
| D · 12 Diffusion stages | Bind a small complete pipeline with real weights, conditioning, iterative denoising and final decode. | 03, 07 | Fixed-seed output within a declared tolerance, stage peaks, safe cancellation and completion through both public entrypoints. |
| D · 13 Device qualification | Qualify representative packages and concurrent instances on one NVIDIA CUDA GPU. | 09, 11, 12 | Reproduce SDK and service outputs and record same-GPU memory use and execution timelines. |
| E · 14 Mixed-load acceptance | Run decision, timestamped ASR, embedding and background generation, then substitute background diffusion. | 06, 09, 11, 12 | Identical arrivals and grants, predeclared foreground limits, tail latency, audio backlog, per-task throughput, diffusion completion and peak bytes. |
| E · 15 Overload and recovery | Exercise sustained overload, worker crash and rejected startup while other instances are busy. | 13, 14 | Measured rejection, release and recovery, intact healthy outputs, session ordering and bounded backlog under the declared overload policy. |
| E · 16 Default selection | Select qualified defaults per workload/device, document support and retain rollback to previous profiles. | 14, 15 | Paired rerun of release candidates including SDK, service and fastest measured official decode arm. Publish regressions and accuracy alongside speed. |

PR 09 delivers the first end-to-end scheduling result. ASR and diffusion adapter work can start independently after their prerequisites. The serial GPU benchmark protocol still applies when implementation work proceeds in parallel. Merge count measures delivery progress. Performance and reliability claims require the corresponding hardware evidence.

Choose the interactive or throughput default from the measured trade-off. Under sustainable load a new default must preserve output acceptance and the declared foreground deadlines/backlog limits. Compare background useful throughput at matched foreground service levels. For deadline misses compare counts as well as percentiles, with enough distinct requests to support the tail metric. Under overload measure rejection and recovery. Specify workload-specific limits before the comparison. Keep regressions or inconclusive variants opt-in. The published decode ratios and fixture coverage are baselines for this work.

A cooperative yield hint now uses the same session-capacity check as dispatch. In a real service replay a CPU replica held an input stream while a GPU worker ran an eight-update turn. With one CPU slot the new urgent request required the GPU. The old worker finished all eight updates before the request ran. The current worker yielded after the first update and resumed for the other seven. With two CPU slots both services routed the urgent request to the CPU and the GPU kept its full turn. The worker used a controlled barrier after its first tensor update to compare arrival order. [Service replay](../replays/scheduler/replica_yield.py) · [Recorded device choices and turn widths](../replays/evidence/stage-composition/mixed/replica-yield.json)

Turn-budget selection also checks the placement of a waiting deadline request. A sole unbound request can leave the selected worker its full slice when an independent resident replica has a free session, idle compute queues, sufficient opening memory, and an estimated response within the target. With multiple runnable peers the dispatcher keeps the competing deadline until admission assigns the spare capacity. Workers receive the resulting budget through the existing step command. [Turn routing](../src/platform/crates/dispatch/src/queue/turn_routes.rs) · [Admission regression](../src/platform/crates/dispatch/tests/admission.rs) · [Device and model replays](../replays/evidence/stage-composition/owner-routing/warm-replica-budget/README.md)

The dispatcher's hard-deadline timer belongs to machine control. It remembers the earliest admitted request deadline by request ID and due time on the dispatcher clock. If the request completes or its ID is reused, the live queue determines the next wake. A worker's per-turn budget and a stream's soft response target remain separate. [Deadline handling](../src/platform/crates/dispatch/src/queue/deadlines.rs) · [Service and hardware measurements](../replays/evidence/stage-composition/owner-routing/deadline-wake/README.md)

Explicit cancellation and hard deadlines signal the instance currently executing the request. A cooperative worker can return at its next supported boundary. The controller retains the session grant until the worker acknowledges cleanup. Cancelling an idle session leaves the running peer on the same worker uninterrupted.

### Calibrated handoff during a worker turn

With `MUXRT_COOPERATIVE_YIELD=1`, an interactive policy can request
a safe boundary for an equal-priority first step. The opening must match
the calibrated input range of one unambiguous warm deployment with one
compute queue and an available session slot. The interactive policies
reserve one third of `opening_slack_us` for dispatch, delivery and timing variation,
rounded down to whole microseconds. The dispatcher subtracts elapsed
queue time from the rest. It requests a handoff when predicted queue
occupancy exceeds the remainder or the duration is unknown. This empirical
margin only affects the optional hint. It leaves hard deadlines and
admission unchanged. Custom policies retain the full waiting budget
unless they override `handoff_wait_us`. Every active row must allow this handoff. A competing deadline,
input target or matching opening hint protects the active row from this
equal-priority rule. Explicit priority and deadline rules still apply.

The dispatcher tracks the opening per request, independently of worker
residency. A committed token, stream delta or input boundary ends protection
for that opening. A partial work receipt without any of these keeps it.
Subsequent input chunks can use their own response targets. Every row must
remain eligible for an equal-priority handoff, including after a batch changes
membership. Run the [service replay](../replays/scheduler/opening_handoff.py)
with `python replays/scheduler/opening_handoff.py OLD_BINARY NEW_BINARY OUTPUT_JSON`
from a Python environment with CUDA PyTorch. The two workers use a barrier to
control arrival order. This tests turn ordering and resumption, without
measuring wall-clock latency.

After coalescing a new turn the service clears the previous hint. It
rechecks already queued calibrated openings before sending the worker
command, since a request can arrive while another instance owns the queue.
The dispatcher uses the same unique warm route, admission and priority
checks as for a live arrival. It can signal only the owner about to run.
If any row in that turn has waited through two or more dispatcher ticks,
the service skips this extra hint so the row can make progress. New
arrivals and rechecks after load receipts also respect that guard for
equal-priority calibrated openings. They can still signal higher priority
or deadline-sensitive work under the usual rules. Age uses the existing
machine-wide scheduler clock. Ticket order and explicit cancellation
are unchanged.

The worker chooses its safe points. The existing ticket rotation admits
waiting peers when the turn returns. An interrupted turn that returns
partial work without tokens, final output or an input boundary remains
in the accounting and trace. It does not update normal turn duration
estimates. A worker that cannot interrupt a turn may still miss the target.
