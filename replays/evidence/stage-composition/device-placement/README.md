# Native planning and device plugin placement

The native indexed-release resolver selects the package checkpoint format and group before worker activation. The same fixture offers a preferred native profile with a declared checkpoint format and an alternative without one. An optional Python executable that records invocation and exits was placed on PATH. The preferred profile resolved without invoking it, and its group matched the Python planner byte for byte, including an escaped supplementary Unicode character. [Registry test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/release_index.py)

The catalog accepted an out-of-tree provider with two device classes and a host memory domain. GPU-only placement called its binder for the single ready GPU. The service and direct SDK ran the same counter through that queue. This is a host-backed protocol fixture. [Provider test](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/device_plugins.py)

On a physical Intel NPU, the built-in queue and an external provider with a different queue name ran the same compiled diffusion release. Both activated the same stage binding, held a 145 MiB host grant, executed three denoising steps and returned the same latent. The direct SDK also reproduced the external provider result. Driver busy counters advanced on all three calls. [NPU receipts](queues.json)

## GPU service measurements

Three installed language models ran sequentially on an RTX 5060 Ti, using their original short and long frozen inputs, stop policies, four warmups, batch one and worker CPUs 0–7. The 0.8B package binds a layer-turn prefill provider and a recurrent verifier. The 4B and 8B packages use their respective speculative decoding and graph bindings. Each trace has a matching request-policy and binary receipt. [Service traces](suite) · [Matched historical comparison](suite-report.json)

All 388 output sequences matched the frozen reference. 0 of 12 throughput measurements reached the corresponding archived high. The largest shortfall was 0.14% for 4b-short decode tok s. This run does not qualify the strict historical-best performance target.

A separate instrumented 48-request replay of the 0.8B short workload measured a median of 186.71 ms from client submission to completion. The median time to first dispatch was 0.015 ms. Worker steps accounted for 98.87% of summed client time. This includes Python and model-side orchestration as well as GPU work. The median paired difference between client time and the sum of worker step times was 2.13 ms. The uninstrumented traces supply throughput measurements. [Timing summary](timing.json) · [Step-level trace](timed-short.jsonl.gz)
