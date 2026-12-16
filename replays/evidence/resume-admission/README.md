# Continuation batch admission

The same standalone [benchmark](../../benchmarks/scheduler_ticks/resume_admission.rs)
ran with dispatch from 94520722 and bfcbd6fc. To reproduce the baseline
apply only the new benchmark file and its Cargo registration to 94520722.
Build each with `cargo build --release -p dispatch --bench resume_admission`
and run the executable under `target/release/deps` with `taskset -c 3`.
The host used an Intel Core Ultra 7 265K and rustc 1.88.0.

Each process measured 500 warm dispatches per case after discarding 50.
Run order was before, after, after, before. Each JSONL archive contains
two runs. Each cell below is the pooled median in nanoseconds before
and after. The timer covers Dispatcher::coalesce, excluding leader
selection, worker execution and completion. All requests already own
sessions and share a compatibility group. Mixed rows rotate through
powers of two from 1 to 32 units. Timed rows use a 1000 ms batch slice.
The benchmark checks the resumed width on every dispatch.

| Width | Uniform | Mixed | Uniform timed | Mixed timed |
|---|---:|---:|---:|---:|
| 2 | 316 / 277 | 505 / 362 | 317 / 282 | 436 / 399 |
| 4 | 590 / 481 | 1005.5 / 610 | 603 / 509 | 1032 / 914 |
| 16 | 2660 / 1764 | 4781.5 / 2161.5 | 2673 / 1924 | 4826 / 4259 |
| 64 | 11602 / 6966.5 | 19778 / 7849 | 11426.5 / 7591.5 | 19933 / 15579.5 |

The separate CUDA check used the release CLI from bfcbd6fc with
the four frozen first-round plans from the [profile replay](../agent-mix/bf16-matrix/alternate/profile-layouts/README.md).
The same replay function exercised seed 94724631 with both output
lengths on each plan. The 64 burst digests and four sampled GPU peaks
in `cuda.json.gz` match that round. This is a correctness check.
A scheduler microbenchmark cannot establish an end-to-end throughput gain.
