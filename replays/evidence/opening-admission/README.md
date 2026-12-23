# Opening admission under queue and memory pressure

The instance batcher retains the oldest opening tickets in groups
bounded by twice the remaining width. The dispatcher checks additional
workspace and session costs in physical domain order. It borrows
existing workspace maps until a grant needs merging or the final
selection needs ownership. Resume proposals stay available for later
admission when a candidate exceeds a time or work budget.

## Host measurements

We timed only `Dispatcher::coalesce` after reserving a leader on an
Intel Core Ultra 7 265K, rustc 1.88.0, logical CPU 2. All figures are
pooled medians in nanoseconds. A is 837e69f1 with the opening benchmark
and its Cargo registration copied from B. B is 38e0a913. For each
benchmark the run order was A B B A B A A B. Lower times are better.
The percentage is 100 × (1 − B/A).

The [opening benchmark](../../benchmarks/scheduler_ticks/opening_admission.rs)
builds a fresh queue of compatible jobs with permuted string IDs.
Capacity covers one MiB of weights, four MiB of workspace and one
MiB per available session. The session limit equals the declared
width. The pool fits either that width or half. Every sample asserts
the requested ticket prefix and admitted width. Each start discards
10 samples and measures 101 per case.

| Width | Queue | Sessions that fit | A ns | B ns | Reduction |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 4 | 1028 | 753.5 | 26.7% |
| 4 | 4 | 2 | 818 | 617.5 | 24.5% |
| 16 | 16 | 16 | 3204 | 2292.5 | 28.4% |
| 16 | 16 | 8 | 2155 | 1691.5 | 21.5% |
| 64 | 64 | 64 | 11932 | 8384 | 29.7% |
| 64 | 64 | 32 | 7279.5 | 5208 | 28.5% |
| 4 | 64 | 4 | 3065 | 2282.5 | 25.5% |
| 4 | 64 | 2 | 2903 | 2185 | 24.7% |
| 4 | 1024 | 4 | 38243.5 | 30342.5 | 20.7% |
| 4 | 1024 | 2 | 38802 | 29733.5 | 23.4% |
| 16 | 1024 | 16 | 40555 | 32811 | 19.1% |
| 16 | 1024 | 8 | 38825 | 31953.5 | 17.7% |

The [resume benchmark](../resume-admission/README.md) measures 500
dispatches after 50 warmups per case. Mixed workloads vary per-row work.
Timed cases have a 1000 ms batch slice. One case took 2 ns longer.

| Width | Mixed | Timed | A ns | B ns | Reduction |
|---:|---|---|---:|---:|---:|
| 2 | False | False | 289 | 286 | 1.0% |
| 2 | False | True | 287 | 283 | 1.4% |
| 2 | True | False | 360 | 353 | 1.9% |
| 2 | True | True | 412 | 414 | -0.5% |
| 4 | False | False | 501 | 462 | 7.8% |
| 4 | False | True | 527 | 486 | 7.8% |
| 4 | True | False | 628 | 587 | 6.5% |
| 4 | True | True | 930 | 885 | 4.8% |
| 16 | False | False | 1796 | 1721 | 4.2% |
| 16 | False | True | 1986 | 1824 | 8.2% |
| 16 | True | False | 2162 | 1976 | 8.6% |
| 16 | True | True | 4238 | 3997 | 5.7% |
| 64 | False | False | 7136 | 6780.5 | 5.0% |
| 64 | False | True | 7732.5 | 7206 | 6.8% |
| 64 | True | False | 8011 | 7465 | 6.8% |
| 64 | True | True | 16207.5 | 15697.5 | 3.1% |

Build each revision with the following command. Run each executable
from `target/release/deps` using `taskset -c 2`. The compressed JSONL
files contain chronological stdout, 12 lines per opening run and 16
per resume run. For each case, pool the `ns` arrays from zero-based
starts 0, 3, 5 and 6 for A and the remaining four for B.

```sh
cargo build --release -p dispatch --bench opening_admission --bench resume_admission
```

## CUDA correctness check

We also ran the release host before and after the scheduler change
(03007d14 and 38e0a913) with the same stock CUDA worker from 1cf98abf
on one RTX 5060 Ti. We froze the resolved [2% tolerance layouts](../agent-mix/bf16-matrix/alternate/completion-slack/README.md)
and used the [profile replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/profile_layouts.py)
with seed 94724631. Each model ran eight four-request groups with one
and 64 output tokens. All 32 burst digests matched across hosts in
`cuda.json.gz`. Peak samples were 2318 MiB for Qwen3-0.6B and 5134 MiB
for SmolLM2-1.7B-Instruct in both runs. This checks output retention
on these workloads. The host timings exclude model execution, request
ranking, queue insertion and response handling. They do not establish
end-to-end throughput or accuracy against external engines.
