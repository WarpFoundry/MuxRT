# Single-GPU native execution audit

This audit follows the [four-model service replay](../replays/evidence/agent-mix/README.md).
All four models are warm on one GPU. The replay exercises competition for
compute. It cannot establish how well a cold model replaces a resident.

| Decision | State owner and interface | What the replay can verify |
|---|---|---|
| Submit work | The [transport](../src/platform/crates/host/src/service/transport.rs) passes opaque input and scheduling metadata to the service. The client controls arrival times. | Compare planned and actual send times. Include queueing and complete JSON delivery in latency. |
| Choose work | The [dispatcher](../src/platform/crates/dispatch/src/queue/admission.rs) checks queues and capacity. [Policy](../src/platform/crates/dispatch/src/policy.rs) ranks eligible work. | Change priority alone, then change yield boundaries with priorities fixed. Inspect dispatch and finish timestamps. |
| Grant memory | The [ledger](../src/platform/crates/dispatch/src/ledger.rs) accounts for current owners until retirement is acknowledged. [Activation](../src/platform/crates/host/src/worker/activation.rs) sends the peak and verifies a readiness receipt. | Compare the granted peak with physical backing, live allocations at activation and sampled process memory separately. |
| Allocate memory | Each worker owns a [private CUDA pool](../src/plugins/devices/cuda/native/include/muxrt/cuda_fixed_pool.hpp). It measures context cost, deducts outside headroom, rounds down to 32 MiB and touches the full pool before loading. | A free slice inside a retained pool remains unavailable to other workers. Changing request priority alone cannot free that backing. |
| Execute a turn | The host forwards a remaining [step budget](../src/platform/crates/contracts/src/execution.rs). The [model session](../src/platform/native/include/muxrt/model_worker.hpp) owns progress and returns completed work. | Check phase order and output. Cooperative yielding can overrun by a block plus completion overhead. |
| Resume or retire | [Reclaim](../src/platform/crates/dispatch/src/queue/reclaim.rs) tracks revocation acknowledgements. [Parking](../src/platform/crates/dispatch/src/queue/parking.rs) requires explicit checkpoint support. | A paused SD session keeps latent state and activations. Its safe execution boundary alone grants no right to evict that memory. |

## Progress and remaining checks

1. [Measured fixed grants](../replays/evidence/agent-mix/capacity/README.md)
   cover both maximum text contexts and both graph widths. The
   [dense plan](../extensions/dense-cuda/checkpoint.hpp) now counts the
   [decoder](../extensions/dense-cuda/decoder.cuh) buffers by shape.
   SD simulates activation lifetimes and Whisper shares a counting pass
   with its allocation path. Repeat on other CUDA devices before drawing
   conclusions about the context allowance.
2. The [idle retirement replay](../replays/evidence/agent-mix/residency/README.md)
   changes a five-model working set to admit a sixth model, then restores
   the original set. The dispatcher protects unbacked fixed grants until
   the unload receipt and checks a fresh sample before the next retirement.
   Measure in-flight host and device peaks separately. Active eviction
   would require explicit export and restore support.
3. Compare completed work per second at increasing offered load. A fixed
   arrival schedule caps observed throughput. Count overdue background work
   as well as foreground latency. Trace whether coarser turns provide more
   opportunities to batch requests for the same model.
4. Keep task names, block cursors, token layouts and CUDA allocation calls
   outside the scheduler. Any new placement policy should run against the
   same requests and lifecycle receipts without modifying the model worker.
