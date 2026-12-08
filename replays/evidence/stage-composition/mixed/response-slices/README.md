# Streaming response targets and cooperative turn budgets

An ordinary request can age into the next turn while a same-priority input response is runnable. The baseline gave the waiting peer its whole service slice even when the stream had an unknown response tail. Commit 48a661c allows that peer to run and bounds its optional work at the next safe point. Commit 6ab058f also preserves an active hard deadline against an equal-priority soft input target. A deterministic service replay holds the worker inside its first verification round before submitting the input. The ordinary request yields after one round and then executes seven. The hard-deadline request executes all eight together. The previous controller split both. Run `python3 -m tests.scheduler.arrival_yield SERVICE`.

The GPU comparisons use the same four packages, confirmed stage bindings and fixed grants as the [coincident workload](../README.md#coincident-arrivals). Each start serves six audio chunks with a 120 ms target. All starts preserved partial transcripts, audio tokens, cancellation and peer controls. Every audio boundary in this comparison met the target. The previous [load-receipt replay](../../worker-pipe/load-receipt/README.md) includes a miss and remains part of the record.

| Arrival pattern and controllers | Control | Changed |
| --- | ---: | ---: |
| Coincident, aging change only, audio P95 (24 requests per arm) | 90.19 ms | 100.23 ms |
| Coincident, both changes, audio P95 (12 requests per arm) | 88.94 ms | 91.28 ms |
| Generation starts 80 ms before audio, both changes, final audio response (two starts) | 96.36 / 92.86 ms | 74.22 / 69.84 ms |
| Same paced run, generation occupying the device during the final audio response | 34.21 / 32.65 ms | 11.96 / 8.84 ms |
| Same paced run, generation throughput | 281.74 tok/s | 282.34 tok/s |

Coincident arrivals include variation in which client first acquires the device. In the first experiment the audio request in two changed runs waited over 30 ms for its first dispatch. The tests establish a shorter competing turn under paced contention and show mixed tail-latency results under simultaneous arrival. Control and aged runs used ABBA/BAAB order, final and control ran ABBA, and paced control and final ran ABBA. The raw archive also includes the final controller's fixed and elastic CUDA/NPU DDIM routing results. Both placed the flexible request on NPU and the restricted request on CUDA.

Reproduce with `replays.benchmarks.decoder_contention.mixed`, the four packages and options in the [shared-GPU protocol](../README.md). Use `--coincident-arrivals` for simultaneous traffic or omit it for paced traffic. The control binary was built at 8158bcf, the aging binary at 48a661c and the final binary at 6ab058f. [Pooled and per-start results](summary.json) · [Raw traces and cross-device routing](trials.json.gz)
