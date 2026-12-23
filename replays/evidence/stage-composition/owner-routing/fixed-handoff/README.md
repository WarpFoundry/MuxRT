# Cooperative handoff for a cold fixed instance

The dispatcher decides whether to ask a running model for its next safe
boundary. The model owns that boundary. When every blocking worker has a fixed
allocation, returning from a turn preserves those allocations. For a cold fixed
route, the dispatcher now consults the admission ledger and sampled physical
headroom before signaling the owners. A recovered sample can trigger a handoff
while the waiting request is still queued. Elastic owners can still return
workspace at a boundary. The launcher's final grant check runs independently.

## Controlled headroom on a real CUDA device

Both model instances executed a counter on the same GPU with real 1,024 MiB
fixed grants. A controlled device probe supplied precise free-memory
observations. The foreground arrived during the first step of a three-step
background request. Both builds produced final counter values of 3 and 5.

| Scenario | Previous background turns | Current background turns | Foreground dispatch |
| --- | --- | --- | --- |
| Keep observed memory at 1,023 MiB until background completion | 1 + 2 | 3 | After the background finishes |
| Raise the observation from 1,023 to 1,024 MiB during the first step | 1 + 2 | 1 + 2 | Between the two background turns |

At 1,023 MiB only the previous controller signaled the worker. In the recovery
case the current controller signaled on the new sample without another client
submission. Both tests supplied 2,048 MiB before cold startup, enough for the
new grant and any outstanding part of the active grant. A scheduling hint gives
the foreground an opportunity to run. The launcher checks free memory and
lifetime grants across cooperating processes before admitting it.
[GPU receipts](handoff.json) · [Reproduction](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/fixed_handoff.py)

The dispatcher regression also covers an NPU queue backed by a separate CPU
memory domain, and an elastic owner. On the physical Intel NPU, the earlier
workload reproduced its output and the capacity trial rejected a 45 MiB
shortfall while its peer continued. [NPU replay](npu.json) · [NPU denial](npu-denial.json)

On CUDA, the Omni Thinker matched greedy reference outputs for audio, image
and combined inputs. Interleaved requests retained their independent outputs.
A failed diffusion batch member left the other three outputs intact.
[Omni replay](omni.json.gz) · [Diffusion replay](diffusion.json)

## Four already resident models

The A–B–B–A comparison used the same release identities, bindings, worker CPU
affinity, GPU grants and coincident arrival schedule. Each arm had two service
starts and twelve measured requests per role. At this sample count P95 is the
largest observed latency. All outputs matched and the audio deadline was met
throughout. Since the four models were already resident, differences here
describe repeatability under contention. The controlled CUDA trial above
isolates the behavior of cold requests. [Raw runs](mixed.json.gz) · [Tail attribution](mixed-summary.json)

| Metric | Previous | Current |
| --- | ---: | ---: |
| Asr arrival to completion P95 (ms) | 36.19 | 33.97 |
| Generation arrival to completion P95 (ms) | 370.67 | 369.47 |
| Embedding arrival to completion P95 (ms) | 14.02 | 12.97 |
| Decision arrival to completion P95 (ms) | 12.10 | 12.10 |
| Generation (tokens per active second) | 361.11 | 364.31 |

The current embedding P95 request waited 7.90 ms before
its first dispatch. One generation prefill turn overlapped this wait for
6.70 ms. It committed 1 layer and its
worker reported 5.88 ms for the complete step. The
worker timer excludes opening the session. This attribution measures one real
blocking turn and leaves CPU launch and GPU execution combined.

The first current mixed start reached 1 of five per-metric
records among 228 previously archived starts.
Six isolated language panels matched all 388 frozen requests and achieved
0 of 12 historical throughput records. [Mixed history](mixed-history.json) · [Language history](language-report.json)
