# Borrowed inputs for cooperative worker sessions

Commit 9119387 writes the OPEN frame from the caller's request. An inputs array can be streamed through the bounded pipe writer without building a second JSON tree. Journaling receives the operation and request ID. A negotiated terminal INFER call uses the existing encoding. All arms use the public local service. The elapsed times include the client request and reply.

| Measurement | Previous | Borrowed OPEN |
| --- | ---: | ---: |
| CPU, 16 integers, median | 63 µs | 62 µs |
| CPU, 8,192 integers, median | 1,305 µs | 1,220 µs |
| CPU, 65,536 integers, median | 8,680 µs | 8,133 µs |
| CPU, 65,536 integers, P95 | 9,156 µs | 8,603 µs |
| Coincident GPU audio, P95 | 117.59 ms | 91.71 ms |
| Coincident GPU generation, tokens per active second | 282.36 | 282.47 |
| Short NPU, median/P95 | 929 / 1,692 µs | 1,009 / 1,607 µs |
| Warm NPU, median/P95 | 1,758 / 2,188 µs | 1,549 / 2,041 µs |

The CPU model returns the array length and sum for each request. Run `taskset -c 0-7 python3 replays/benchmarks/scheduler_ticks/request_inputs.py PREVIOUS CURRENT OUTPUT`. Four independent starts per executable served 60 measured requests at each size after 16 warmups. All results matched. At the intermediate size P95 increased from 1,830 to 1,871 µs. The 65,536-integer case improved at both quantiles and in each start's median.

The GPU comparison reused the [coincident-arrival protocol](../../mixed/coincident/summary.json), original clip, stage bindings and fixed grants. Both controllers ran twice in current/previous/previous/current order. All 24 audio chunks met the 120 ms target. The archived token sequences, partial transcripts and decision outputs matched, and the maximum embedding difference was below 1e-6. The table's P95 audio time is the maximum of the twelve arrivals per controller.

The Intel NPU experiment used the [single-call protocol](../../npu/stateless-inference/README.md) and fixed MNIST graph. Two earlier prototypes changed both OPEN and INFER frames. Each had a slower short NPU median and P95 than its paired control. The shipped controller retains the previous INFER encoding. Its short NPU median still varied upwards in the final crossover, while both warmed quantiles improved. The summary records the three separate crossovers and executable hashes.

[Statistics](summary.json) · [CPU samples](cpu.json.gz) · [Mixed GPU receipts](gpu.json.gz) · [NPU receipts](npu.json.gz)
