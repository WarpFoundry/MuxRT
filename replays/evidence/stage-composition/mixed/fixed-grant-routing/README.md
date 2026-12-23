# A cold replica competing for a fixed device grant

The socket replay started a real 1,024 MiB fixed CUDA instance on an RTX 5060 Ti. Each fixed worker's driver-backed private pool held 768 MiB inside its grant. A CPU worker then began eight tensor updates and waited at its first safe boundary until the service accepted an unpinned urgent request. A second CUDA replica of the requested model needed another 1,024 MiB. All four service starts used the same hardware, and each retired its fixed instances before the next start.

| Configured GPU budget | Previous controller | Updated controller | Fixed GPU owners after the request |
| --- | --- | --- | --- |
| 2,047 MiB | CPU ran eight updates before serving the arrival | CPU ran one update, served the arrival, then resumed seven | Original instance |
| 2,048 MiB | Foreground used the cold GPU replica, CPU kept its turn | Same | Original instance and new replica |

The controlled barrier verifies dispatch order. The grant comparison counts the full reserved envelope, including headroom outside the physically backed pool. [Service fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/scheduler/fixed_replica_yield.py) · [Outputs and receipts](routing.json)

## Dispatcher CPU cost

Sixteen fixed instances shared one logical memory domain. Four process starts per build ran on CPU 0 in two control/candidate/candidate/control cycles. Each start measured 100,000 calls per operation after 1,000 warm-ups. The control here already contains the cold-replica routing fix. The candidate also builds the fixed ledger on demand and skips yield selection when all workers are idle. The median across starts is in nanoseconds per dispatcher call.

| Operation | Control | Candidate |
| --- | ---: | ---: |
| Check capacity denials with a ready request targeting a warm instance | 311.96 | 81.01 |
| Check capacity denials when the request already owns a running turn | 224.74 | 7.85 |
| Select yield targets when every worker is idle | 437.53 | 24.35 |

Run `cargo bench -p dispatch --bench fixed_grants` to exercise this path. [Raw host measurements](dispatch-cost.json)

## End-to-end crossover

Qwen generation, Whisper audio, BGE and a decision package shared the GPU. Two starts per controller ran serially in control/candidate/candidate/control order. Both arms reproduced the frozen outputs, kept all four grants, and met all 12 audio deadlines. Each role had 12 requests per arm, making nearest-rank P95 the maximum. The control in this comparison predates both dispatcher changes.

| Controller | Generation, active tok/s | Generation P95, ms | Speech P95, ms | Embedding P95, ms | Decision P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous | 338.19 | 411.79 | 54.03 | 17.30 | 17.97 |
| Updated | 335.78 | 422.11 | 69.59 | 18.86 | 19.58 |

The slowest updated speech request spent 8.69 ms before its first dispatch, 49.61 ms in speech dispatches and 8.69 ms between turns. The other updated start completed its slowest speech request in 53.56 ms from scheduled arrival. The host microbenchmark establishes lower control-plane overhead; this end-to-end pair recorded lower generation throughput and higher response tails. [Run statistics and service digests](summary.json) · [Raw traces](trials.json.gz)


### Reverse launch order

A second crossover ran candidate/control/control/candidate with the same binaries and inputs. Both arms again kept the expected grants and outputs. Pooling the two orders gives four service starts and 24 requests per role per arm. Nearest-rank P95 now selects the second-largest observation. All eight starts are included.

| Starts | Controller | Generation, active tok/s | Generation P95, ms | Speech P95, ms | Embedding P95, ms | Decision P95, ms | Missed audio deadlines |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Reverse order | control | 337.12 | 409.80 | 57.01 | 20.01 | 20.42 | 0 |
| Reverse order | candidate | 335.41 | 416.95 | 58.00 | 21.81 | 17.11 | 0 |
| Both orders | control | 337.65 | 409.80 | 54.03 | 19.73 | 17.97 | 0 |
| Both orders | candidate | 335.60 | 416.95 | 58.00 | 19.37 | 17.11 | 0 |

[Reverse-order and combined report](confirmation.json) · [Additional raw trials](confirmation.json.gz)

## Warm Intel NPU latency

Eight serial service starts used the same compiled MNIST graph and Level Zero worker on Intel AI Boost. The order was candidate/control/control/candidate/control/candidate/candidate/control. Each start used CPUs 0–7, discarded 64 warm-ups and timed 301 socket requests. Every start observed NPU activity, returned class 3, matched the SDK output and rejected the incompatible warm-up shape.

| Controller | Requests | Median, µs | P95, µs |
| --- | ---: | ---: | ---: |
| Previous | 1,204 | 1412.39 | 1822.63 |
| Updated | 1,204 | 1466.72 | 1819.34 |

The two controllers used the same native worker and graph. The warmed single-model comparison measures client-to-service latency. [Summary and controller digests](npu.json) · [Raw latency samples and activity receipts](npu-trials.json.gz)
