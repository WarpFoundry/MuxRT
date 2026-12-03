# Intel NPU queue completion modes

The control used the default Level Zero queue mode, submitted its command list, and waited for queue completion. The candidate set the queue descriptor mode to ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS and omitted the separate queue synchronization call. Both executables were compiled from the current native worker with the same compiler and optimization flags. Each ran the same fixed MNIST graph on Intel AI Boost through the single-call MuxRT service. All 24 starts checked hardware activity, class 3, SDK parity, and rejection of an incorrect warmup shape.

With CPUs 0–7, each start served 64 warmup requests and 301 measured requests. The initial crossover used candidate/control/control/candidate/control/candidate/candidate/control. The second reversed every assignment. The short replay used the first order, inherited CPU placement and 101 measured requests per start. Durations span the client request and reply.

| Condition | Default median/P95, µs | Synchronous median/P95, µs |
| --- | ---: | ---: |
| Warm | 1745 / 2156 | 1722 / 2119 |
| Warm, reversed | 1722 / 2169 | 1691 / 2077 |
| Short | 1094 / 1754 | 1213 / 2026 |

The synchronous queue improved both warm trials and regressed on short arrivals. MuxRT retains the default queue mode. These results apply to this compiled graph and host. Reproduce with the package, command and clocks from the [single-call comparison](../stateless-inference/README.md). [Executable hashes and pooled statistics](summary.json) · [Raw requests](trials.json.gz)
