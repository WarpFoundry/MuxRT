# MuxRT first-release pull request plan

Planning baseline `f7ac1b6`. The release goal is to run user-supplied optimized packages from disk or an index under the same fixed admission rules, then quantify the cost of MuxRT under single-model and mixed workloads. The six numbers below identify proposed changes in this document.

| PR | Deliverable | Depends on |
| --- | --- | --- |
| 1 | Load a local native ABI 1 package through the Rust SDK and CLI | Baseline |
| 2 | Resolve mixed deployments one row at a time | 1 |
| 3 | Turn the four-model scheduling replay into a repeatable comparison | Baseline |
| 4 | Verify fixed admission, fault isolation and quota return under contention | 2, 3 |
| 5 | Compare direct execution, SDK and service with the same W8 model package | Baseline |
| 6 | Publish hardware results and decide release readiness | 2, 3, 4, 5 |

Start implementation with PR 1. Capture the baseline for PRs 3 and 5 before changing scheduler behavior. Their harness development can overlap the loader changes. Reserve the test machine for one benchmark run at a time. The mixed workload deliberately issues concurrent requests inside that run.

## PR 1 — Load a local native package in Rust

**Change.** Support a local-only deployment using the existing `{"models":[{"path":"…"}]}` syntax. Read the ABI 1 JSON manifest relative to the deployment file, hash the declared artifacts incrementally and compute the publisher's content revision. Extract shared role validation and revision calculation from the index reader. Pass the result to the existing target binder and verified installer. Device adapters retain ownership of hardware and graph checks. A recognized but invalid native package returns a binding or installation error.

**Review surface.** The implementation belongs under the [deployment entry point](../../src/platform/crates/host/src/deployment.rs) and its [index](../../src/platform/crates/host/src/deployment/index.rs) and [binding](../../src/platform/crates/host/src/deployment/binding.rs) modules. Compare with the [current local package contract](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/model_package.py). Preserve the local rule that multiple eligible named profiles on the selected physical queue can produce multiple plans. Cloud deployments rank candidates and select one.

**Merge evidence.** A fixture published from the same directory produces identical revisions, target files, worker executable flags and fixed grants for the same target. Moving the directory preserves the revision. Changing one weight changes it. Missing files, duplicate roles and a file changed between resolution and first installation produce errors. Exercise relative paths, GPU default placement, explicit NPU placement and profiles. Use the [packed CUDA executable](../../src/products/muxrt/examples/native_projection) and the single compiled Intel graph from the [hardware replay](../../replays/evidence/native-cloud-deployment.json). Resolve and execute the native fixture with Python absent through the service and direct SDK. Keep the existing [index regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/release_index.py) green.

## PR 2 — Compose native, cloud and optional adapter rows

**Change.** Classify each deployment row once. Build inventory once and accumulate plans, workers and prewarm order in one catalog. Route local native rows to PR 1, indexed rows to the existing selector and legacy rows to the optional adapter. Pass that adapter only the rows and inventory it needs. The Rust resolver and Python catalog tool must be callable without recursively invoking one another. Explicit device placement and the current fallback policy still apply per row.

**Review surface.** The [deployment entry point](../../src/platform/crates/host/src/deployment.rs), [optional adapter bridge](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/crates/host/src/deployment/bridge.rs), [catalog tool](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/products/muxrt/tools/catalog.py) and [deployment guide](../cloud-releases.md). Review the merge of worker definitions, duplicate plan IDs, relative paths, profile multiplicity and startup order.

**Merge evidence.** Run three configurations through normal entry points. Local GPU plus indexed NPU must run without Python. The same configuration must restart offline after the indexed artifacts are cached. A native row plus an existing Python worker must preserve both plans and outputs with the adapter installed. Cover a conflicting worker definition, a missing required adapter and a corrupt indexed artifact. Check the reported row and failure stage. An unavailable quota must never change the chosen implementation. Previously generated catalogs remain readable. Run the fixture-based checks in ordinary CI with a supplied inventory. Attach the GPU/NPU execution receipts from a hardware run.

## PR 3 — Freeze the mixed scheduling comparison

**Change.** Extend the existing [paced replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/live_mixture.py) and [pressure scenarios](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/pressure_mixture.py) with a versioned run description and one comparison command. Pin arrival times, reference outputs, audio, model revisions, effective plans, device ceilings and hardware/software identity. Record the session-limit mode separately from each plan's fixed-memory grant.

**Merge evidence.** Reproduce the 110-second workload with 341 ordinary requests, ten 250 ms decisions and ten cancellations. Compare the candidate and baseline serially on the same host. Run three repetitions per build as the proposed sampling protocol. Report deadline hits, decision P95 from scheduled arrival, background tokens completed inside the window and time to drain. Validate reference outputs and terminal request counts. Preserve failed runs and identify a late load generator separately from scheduler delay. The earlier two 10/10 runs are a reference for that configuration. Establish a separate baseline for the fixed-grant configuration. [Historical measurements](../acceptance.md)

## PR 4 — Exercise fixed grants throughout the worker lifecycle

**Change.** Reuse [fixed-residency tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/fixed_residency.py) and [worker isolation tests](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/gpu_instance_isolation.py). Use barriers around startup, ready, cancellation and process exit so the test targets observable states. The scheduler owns logical grants, the launcher coordinates service and SDK leases, and workers report backing and exit. Make a runtime change only in the module that owns a reproduced failure. [Launch leases](../../src/platform/crates/host/src/launch_leases.rs) · [Scheduler admission](../../src/platform/crates/dispatch/src/queue/admission.rs)

| Scenario | Merge evidence |
| --- | --- |
| Two simultaneous starts, capacity for one | Exactly one becomes ready. Startup intervals are serial. The losing start reaches a terminal capacity decision, including the deficient physical domain. |
| A fixed worker serves while another start or SDK load is refused | Check the original PID, a second correct inference and its grant. Repeat on dedicated GPU memory and NPU shared host memory, including the existing 225/226 MiB boundary. |
| Cancel a request, then terminate its worker during a separate active request | Cancellation releases request state while the resident model keeps its fixed grant. Worker failure resolves the affected request and releases the instance grant after confirmed exit. A peer continues serving. |
| Repeated stop, start and crash recovery | The ledger returns to the same baseline after each completed cycle. An independent SDK instance can acquire the released quota. Record observed device usage separately from the logical ledger. |

## PR 5 — Measure runtime overhead on the external 4B W8 package

**Change.** Build a benchmark driver outside the production runtime. Run the original package directly, through `Executor` and through the shared Unix-socket service. Pin the exact model, weights, operators, greedy decoding settings, allocation limits, rendered input IDs and output cap. Use the package's chat template for messages, tools and history. Keep model-specific invocation in the external adapter. The earlier [4B import measurements](../../replays/evidence/4b/local-import-20261130.json.gz) and [output comparisons](../../replays/evidence/4b/cloud-release-replay.json) give reference cases.

**Protocol.** Use the existing throughput dataset v0.2.0 with 256 measured inputs and 32 warmups. Record its archive digest `8b2a311aa111d26185db28d639d7dd88560b93515a4bed888c3691faecac0d79` and the ordered IDs actually run. Record out-of-context inputs and unsupported batch widths explicitly. Try 1, 4, 8 and 16 only within each backend's declared limits. Distinguish client concurrency from actual dispatch width. Run matched configurations serially, rotate the order across three repetitions and report the spread.

**Merge evidence.** Separate first installation, cold start and warm inference. Report prefill and decode tokens/s with token counts and timing boundaries, end-to-end P95, and peak memory by domain. Measure first-token latency only at an observable token event. Label a worker's first-token timestamp separately from a client-observed one. Compare greedy token IDs and the existing top-128 next-token reference under the same numeric settings. Identify any mismatched execution conditions or output divergence before interpreting speed ratios. A smoke run must produce a machine-readable report for all three entry points. Full hardware runs belong in PR 6.

## PR 6 — Publish the release decision

**Change.** Run the accepted harnesses against the release candidate. Commit compact results, input and plan hashes, exact reproduction commands and the baseline/candidate commits under [test evidence](../../replays/evidence). Link the decision from the [acceptance record](../acceptance.md). Contributors should be able to reproduce a result using external weights and ordinary configuration.

**Decision.** Gate correctness on output parity under the declared comparison, isolation of unaffected workers, and full return of exited workers' grants. Compare deadline hits, background work and latency at equal load and equal resource limits. As a proposed triage rule, investigate when all three candidate runs fall on the worse side of the matched baseline range for the same metric. For deadline hits and background work, lower is worse. For P95, higher is worse. Publish the affected configuration and delta. A noisy or unsupported configuration is explicitly unqualified. Any required fix gets a separate PR with a failing replay and a rerun of the affected comparison before sign-off.

The first two PRs can be reverted in reverse dependency order using the previous loader and existing manifests. PRs 3 and 5 deliver test drivers, PR 4 delivers lifecycle coverage, and PR 6 delivers measurements. Keep any production fix separately revertible. Model optimization, additional kernel integrations and new device backends remain in their respective roadmaps.
