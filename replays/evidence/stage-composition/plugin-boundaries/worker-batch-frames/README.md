# Worker command frames for cooperative turns and input batches

The instance executor serializes the tick ID and negotiated timing fields directly into its private pipe. A new batch borrows the admitted requests through serialization. Profiling uses the same batch command with borrowed inputs from each dummy case. The journal receives row IDs when enabled. Model sessions, grants, and the number of worker commands follow the existing ABI. [Worker commands](../../../../../src/platform/crates/host/src/worker/command.rs) · [Profiling](../../../../../src/platform/crates/host/src/profile.rs) · [Recorded journal fields](journal-batches.json)

## Batch input costs

Four requests arrive behind a gated worker on a synthetic CPU queue. All four receive admission acknowledgements before the gate opens. The worker reports the input length, checksum and actual batch width for each row. The timer runs from a FIFO wakeup to reception of all replies. Peak resident memory comes from the controller process high-water mark after that input size. Each size starts a fresh service in previous/current/current/previous order. The 12–19 CPU set used 40 measured batches per start. The single-CPU run used 32. Each start also had one warmup. [Harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/batch_inputs.py) · [Per-start samples on eight cores](cpu12-19.json.gz) · [Single-core samples](cpu13.json.gz)

| Elements per row | CPUs | Previous median (µs) | Current median (µs) | Previous peak (KiB) | Current peak (KiB) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16 | 12-19 | 291.9 | 340.4 | 6,608 | 6,596 |
| 16 | 13 | 179.6 | 171.6 | 6,652 | 6,644 |
| 16,384 | 12-19 | 2,812.2 | 2,400.2 | 11,604 | 9,110 |
| 16,384 | 13 | 3,200.5 | 2,634.1 | 11,782 | 9,182 |
| 65,536 | 12-19 | 13,533.8 | 11,169.9 | 26,770 | 16,598 |
| 65,536 | 13 | 14,421.4 | 12,382.1 | 26,868 | 16,814 |

The smallest multi-core batch also ran across eight further interleaved starts, 80 measured batches per start. Its pooled median changed from 210.9 to 362.4 µs. The single-core and multi-core results differ for this size. [Short-batch samples](small-crossover.json.gz)

## Model and device checks

The cooperative CPU fixture ran 150 measured requests of 80 steps per start with a bound stage provider. The previous controller recorded service inter-tick medians of 14.27, 16.01 µs. The current controller recorded 12.56, 14.11 µs. [No-op CPU measurements](cpu-ticks.json.gz)

Both CUDA startup protocols produced the expected two-row dummy result, a measured peak and a backed fixed grant before the first live inference. A staged native CUDA package ran widths 1, 2 and 4, including a per-row rejection and overlapping short and long streams. The Intel NPU graph released and regained its wider execution grant while keeping the base model loaded. [CUDA profiling](profiled-batches.json) · [Native GPU batches](native-batch.json) · [NPU execution](npu.json)

The frozen four-task replay used the previous/current/current/previous order on one RTX 5060 Ti. Outputs, fixed grants, stage bindings and encoder selections matched the previous archive. The previous and current controllers missed the 120 ms speech target 0 and 0 times, respectively. [Four-task traces](mixed.json.gz) · [Latency summaries](mixed-summary.json) · [Final candidate start against prior runs](mixed-history.json)

All 388 generation requests matched the six frozen panels. 0 of 12 throughput values reached their previous historical highs. The largest gap was 0.312%. A further previous/current/current/previous crossover on the 0.8B short panel reproduced 192 expected outputs. Its pooled request rates were 336.18 and 336.29 tok/s. [Historical comparisons](language.json) · [Short-panel repeats](short-repeats/summary.json) · [Builds and test counts](builds.json)
