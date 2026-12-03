# Multi-model execution and scheduling plan

Design revision, 2026-12-03. The product keeps its four layers and ten responsibility owners. This plan divides task execution into independently loadable parts and defines what the machine scheduler needs from each part. The measurements below describe existing runs. The profile selection contract and rollout gates are proposed changes.

## Decisions from the experiments

| Observation on this machine | Design consequence |
| --- | --- |
| On the 8B short panel, full-span official DSpark and MuxRT linear verification delivered 5.44 tokens per round with identical output in 42/42 trials. Measured round time fell from 50.69 to 29.57 ms. The installed tree delivered 5.96 tokens in 30.02 ms. On the long panel a wider tree delivered 104.11 tok/s against 106.30 for the smaller tree. [Short trials](../tests/evidence/speculative-decode/qwen3-8b/short/report.json) and [long trials](../tests/evidence/speculative-decode/qwen3-8b/long/report.json). | Keep a complete forward or verification round inside the worker, with direct access to its graph and state. Select widths using delivered tokens per elapsed millisecond and latency to the next yield. The best short-panel width is a poor universal default. |
| Short and wide prefill slices produced identical generation to the isolated reference. Median foreground decision wait was 29.69 versus 52.59 ms. Background elapsed time was 587.40 versus 564.15 ms. [Prefill slice replay](../tests/evidence/small-gpu/prefill-slice.json). | Expose a short and a throughput-oriented step only where a runner can implement both. The service can spend a little background throughput to recover foreground latency. |
| A historical four-model fixed-session replay missed all ten 250 ms decision deadlines. The shared-session arm also missed all ten. These are outcomes for those arrivals and revisions. [Fixed replay](../tests/evidence/small-gpu/four-model-110s-fixed.json) and [shared replay](../tests/evidence/small-gpu/four-model-110s-shared.json). | Allocation policy alone cannot establish responsiveness. Replay the arrival trace and measure queuing, blocking and execution separately before attributing a miss. |
| A cooperative denoiser fixture executed on CUDA and Intel NPU, preserved session state and rejected an underfunded graph. [Denoiser receipt](../tests/evidence/intel-npu/cooperative-denoiser.json). | Reuse the existing session and device boundaries. Qualification of a complete diffusion pipeline still needs conditioning, denoising and final decode with production weights. |

## Module boundaries

The service and the standalone SDK share the executor and package contracts. The service arbitrates among applications. The SDK can drive one local instance and still participates in host-wide launch and memory admission.

```mermaid
flowchart TD
    API["HTTP / local clients"] --> Service["Shared service"]
    Service --> Scheduler["Global queues, policy and resource ledger"]
    Scheduler --> Lifecycle["Package resolution, profiling and worker lifecycle"]
    Lifecycle --> Worker["Isolated model worker"]
    Scheduler -->|dispatch a bounded step| Worker
    SDK["Standalone SDK"] --> Worker
    Worker --> Runner["Package-selected task runner"]
    Runner --> Model["Model code, weights and operators"]
    Runner -->|optional| Strategy["Speculative decoding plugin"]
    Strategy -->|verify and commit through model capabilities| Model
    Runner --> State["Session state and logical cache"]
    State --> Placement["Physical allocation and transfer"]
    Model --> Device["Device backend and per-instance graphs"]
    Placement --> Device
    Worker -->|progress, next yield and release receipts| Scheduler
```

| Product module | Owns | Code boundary and planned subdivision |
| --- | --- | --- |
| Global scheduler | Queues, per-device occupied intervals, in-flight grants and request-to-instance bindings | Extend [dispatch](../src/crates/dispatch/src/queue). Routing enumerates compatible plans, admission checks physical resources, reservation commits the chosen grant. |
| Scheduling policy | Choice among feasible instances, batch sizes and step profiles | Extend [policy](../src/crates/dispatch/src/policy.rs) and [deadline prediction](../src/crates/dispatch/src/queue/deadlines.rs). The policy consumes cost and urgency. It never interprets token IDs, audio or latents. |
| Inference executor | Open, advance, cancel and finish operations on one worker | Keep [worker commands](../src/crates/muxrt/src/worker/command.rs) shared with the SDK. Translate service actions in [the scheduled adapter](../src/crates/muxrt/src/worker/scheduled.rs). One dispatch can cover a whole fused step. |
| Model and task plugins | Task order, input preparation, output decoding and model ABI | Split the package adapter from the task runner. Start with one-shot forward and autoregressive generation. Add stream and iterative adapters when backed by a real package. A package can supply its entire runner. |
| Session management | Per-request committed position, pending input, ordering, cancellation and resume | Keep one owner of committed progress. Stream chunks, speculative candidates and denoising iterations become visible at runner-defined boundaries. |
| Placement and transfer | Location, copy lifetime and transfer completion for weights and state | Use [placement](../src/runtime/placement.py) with device-specific physical domains. The scheduler counts occupied memory until a release receipt arrives. |
| Runtime cache | Logical ownership, leases, reusable prefix index and eviction eligibility | Keep the [prefix index](../src/runtime/prefix_cache.py) separate from [physical KV pages](../src/runtime/kv_pages.py). The index references existing pages. Recurrent state, ASR history and latents can each expose a different layout. |
| Devices and operators | Queues, kernels, device buffers, synchronization and graph instances | Keep [device plugins](../src/plugins/devices) and model-supplied operators. Graphs belong to the worker, device and qualified shape. CUDA and NPU profiles have independent timings and memory footprints. |
| Optional decoding and model extensions | Candidate construction, acceptance instrumentation and optional model-specific state | Keep [decoders](../src/plugins/decoding) separate. Move algorithm-specific verifier discovery behind a target capability adapter. Prompt lookup, MTP and tree-based drafts can reuse verified commit mechanics. |
| Discovery, package resolution and lifecycle | Local/cloud package identity, backend compatibility, startup profiling, readiness, crash recovery | Extend [deployment selection](../src/crates/muxrt/src/deployment/selection.rs) and [profiling](../src/crates/muxrt/src/profile.rs). Keep a worker per model instance. A failed candidate releases its startup reservation and leaves healthy instances serving. |

Access protocols and logs span these owners. Propagate request, session, instance and profile identifiers through the existing [journal](../src/crates/muxrt/src/journal.rs). Publish comparable timings for queue wait, device occupancy, transfer, first output and completion.

## Loading and composition

Resolve one executable package per configured model and compatible device. Prefer the hardware-specific package containing architecture, weights and operators. Allow the configured optional Transformers fallback when a matching optimized package is unavailable. A native package can provide its own operators and runner without loading Python or Transformers. Use GPU by default, honor explicit NPU placement, and consider alternate devices only when deployment policy permits them.

The package declares a task entrypoint, supported input bounds and optional execution profiles. A task label can provide a default adapter. The executable contract and capabilities determine the actual combination. Bind and validate it at worker startup. Keep direct function calls, tensors and kernel sequences inside the worker. The proposed folder for reusable execution adapters is `src/plugins/tasks/`. Architecture code, quantization layouts and custom kernels remain distributable in model packages. Add a common adapter after a second compatible implementation demonstrates a shared contract.

| Task or composition | Natural step and owned state | Scheduling decision |
| --- | --- | --- |
| Embedding or one-shot decision | One bounded forward, usually with transient activations | Bucket by compatible shape and profile. Batch small embeddings while their waiting budget permits. Dispatch an urgent decision alone when waiting to fill a batch would consume its slack. |
| Text generation | Prompt slice, then a decode step or verified block. Owns KV or recurrent state and the committed token cursor | Distinguish time to first output from inter-token delay. Use continuous batching only across compatible runnable sessions. Grant a bounded number of rounds. |
| Streaming ASR | Consume the next ordered audio chunk and update encoder state. A decoder may follow | Carry an audio timestamp and latest useful completion time. Track backlog in audio milliseconds. A CTC runner consumes encoder frames. An encoder-decoder package can reuse compatible autoregressive primitives with cross-attention state. |
| Diffusion pipeline | Conditioning, one or more denoising iterations, then final decode. Owns latent, iteration/sampler state and RNG when required | Profile the three stages independently by resolution and shape. Background denoising yields between iterations. Final decode declares its own workspace and uninterrupted duration. |
| User-defined architecture | One complete forward by default, or package-defined resumable steps | Admit using declared resource bounds. A one-shot call occupies the device through completion. Stronger latency commitments require an applicable execution bound. |

Use a cache namespace incorporating model and adapter identity, weight/topology revision, layout, precision and device representation. Include tokenization/position semantics for reusable LLM prefixes. The resource ledger can aggregate bytes across packages while their tensor formats and per-request mutable state remain private.

## Shared scheduling contract

Extend the existing plans, shape observations and worker commands with optional profile information. Existing ABI 1 packages continue through the one-shot or current stepped entrypoints. Names below describe proposed additions to the manifest and worker protocols.

- **At startup** the worker offers supported stage/profile combinations, compatible batch and shape bounds, state layout, fixed memory envelope and legal yield points. Key observations by package digest, operator/decoder version, device and driver, precision, graph shape, maximum context and batch. Under the launch reservation, resample free physical memory, profile cold load and boundary inputs, then reserve the fixed peak before declaring readiness. Serialize competing probes per physical domain, including manual instance starts. An integrated NPU and CPU can consume the same host RAM. Treat a profiled peak as valid within its qualified envelope.
- **Before dispatch** the control plane has queue wait, remaining deadline or stream lag, estimated time to the next yield, effective work per step and compatible batch sizes. Adapt the existing shape and deadline estimators. A measured percentile supports a latency objective. An enforceable hard commitment needs a validated bound. A new or unknown profile stays on the conservative path.
- **At dispatch** filter by deployment, state affinity, device health, fixed grant and available workspace. Estimate completion including the occupied device interval, queue, any startup/transfer and remaining service. Use deadline slack for urgent work and aging or weighted service for eligible background work. Among feasible profiles choose the one with the best measured useful work per device millisecond. Apply any new profile at a legal boundary using resident graphs within the same grant. Device relocation additionally requires compatible state export/import and a net benefit after transfer.
- **After each grant** the worker returns committed progress and units, stage, elapsed time, done/waiting/ready state, and any physical release. A speculative verifier alone owns target-state commit or rollback. Drop tentative branches before advertising progress. Invalidate a profile when the runtime identity changes; avoid switching on a single noisy observation.
- **Under overload** apply backpressure or reject infeasible deadlines, preserve stream order and cancellation, and report the reason. Fixed grants remain private until release. Keep cross-device concurrency for independent work. Permit same-device overlap only where the backend has qualified interference and peak usage.

For example, while background LLM generation runs, a ready embedding batch can wait. An ASR chunk approaches its deadline and a short decision arrives. At the next GPU yield, compare slack including the remaining execution of both requests. Route the decision to a warm NPU replica if permitted, compatible and faster after queueing. Give the GPU to the ASR chunk when another wide decode round would consume its slack. Resume a short verified block while pressure persists, then return to the throughput profile. The scheduler sends a profile and step budget. Every token choice and latent update remains inside its runner.

## Delivery and qualification

| PR | Narrow change | Evidence required before enabling it by default |
| --- | --- | --- |
| 1. Establish the baseline | Freeze arrival traces, package identities and isolated references. Instrument time from dispatch to actual yield and committed work for current runners. | Replay unchanged scheduling on small models, batch one and supported batch sizes. Record cold/warm behavior, queue wait and memory peaks separately. |
| 2. Extract the runner boundary | Adapt one-shot and autoregressive execution. Wrap existing DFlash/DSpark verification and cache commit behind optional target capabilities. Retain public SDK/service behavior and current package loading. | Same-package output and cancellation parity, rollback after rejection, interleaved sessions and cold fallback. Benchmark direct-worker, SDK and full-service paths. |
| 3. Select qualified profiles | Extend the existing policy with stage/shape-specific cost to next yield and useful progress. Add bounded prefill and short/throughput decode choices where already supported. | Paired serial A/B on frozen short and long panels. Show both accuracy and timing relative to the original checkpoint and fastest measured official arm. Report confidence intervals and full request time. |
| 4. Exercise heterogeneous tasks | Add real streaming ASR and a complete small diffusion package as acceptance workloads. Exercise GPU-only and NPU-only packages and concurrent GPU/NPU instances. | Compare isolated reference outputs, audio order, transcription quality, fixed-seed diffusion trajectory/final output within declared numeric tolerance, cancellation and per-instance crash containment. Use the denoiser fixture for regressions. |
| 5. Qualify the shared policy | Replay the same foreground decisions, timestamped ASR, embedding traffic and background generation. Run a separate background diffusion variant. Sweep offered load and repeat with a worker failure. | Match arrivals and per-instance grants. Report decision P95/P99 and missed deadlines, ASR backlog and real-time factor, embedding latency/throughput, LLM TTFT/inter-token latency/decode throughput, diffusion completion, peak bytes and failed admissions. |

Choose the interactive or throughput default from the measured trade-off. Under sustainable load a new default must preserve output acceptance and the declared foreground deadlines/backlog limits. Compare background useful throughput at matched foreground service levels. For deadline misses compare counts as well as percentiles, with enough distinct requests to support the tail metric. Under overload measure rejection and recovery. Specify workload-specific limits before the comparison. Keep regressions or inconclusive variants opt-in. The published decode ratios and fixture coverage are baselines for this work.
