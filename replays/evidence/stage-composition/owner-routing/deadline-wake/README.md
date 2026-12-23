# Hard deadlines in the machine scheduler

The dispatcher keeps one lower bound on the next hard deadline. Admission can move it earlier. Before using it as an exact wake, the dispatcher checks that the request ID still has that due time and is eligible for the wake. When the owner is gone, the live queue supplies the answer. An expiry sweep rebuilds the bound. Request IDs can be reused across worker restarts. A stream's soft response target still influences scheduling, while a hard deadline can expire its request. Fixed allocation and cancellation acknowledgement stay with the existing instance lifecycle. [Implementation](../../../../../src/platform/crates/dispatch/src/queue/deadlines.rs) · [ID reuse and cancellation regressions](../../../../../src/platform/crates/dispatch/tests/admission.rs)

## Scheduler and service cost

Each host measurement polls the next hard deadline and processes expiry through the public dispatcher. The table reports the median of four process means per build, with 10,000 polls per case after warmup on CPU 12. The timed case places a single five-minute deadline halfway through the backlog. Across eight process starts, both build assignments appeared first in a crossover. [Measurements](cpu.json) · [Benchmark](../../../../benchmarks/scheduler_ticks/deadline_routes.rs)

| Queued | Hard deadlines | Before | After |
| ---: | ---: | ---: | ---: |
| 1 | 0 | 35.8 ns | 3.1 ns |
| 1 | 1 | 46.8 ns | 47.8 ns |
| 64 | 0 | 195.4 ns | 3.1 ns |
| 64 | 1 | 205.6 ns | 72.9 ns |
| 512 | 0 | 2,323.0 ns | 3.1 ns |
| 512 | 1 | 2,259.2 ns | 96.0 ns |

A separate line-oriented service test admitted 256 requests behind a gated CPU worker. Timing began at gate release and ended after the client checked the final reply. Every request ID returned once. Four fresh starts per build each performed six drains per condition, on CPUs 12–15. Without a hard deadline the pooled medians were 19.35 and 19.22 ms. With a hard deadline they were 21.55 and 21.59 ms. End-to-end time includes ranking, IPC, the no-op worker and result delivery. [Service harness](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/deadline_backlog.py) · [All 96 drains](cpu.json)

## Expiry, resource ownership and recovery

On CUDA, a queued request with a 100 ms deadline expired at 100.14 ms with zero dispatches. A second request with a 240 ms deadline held its grant until its controlled 480 ms open reached a safe boundary. Its trace recorded denoise then cancel. The service subsequently reported zero session owners and reproduced the numerical reference within 1e-7. A real Whisper stream paused past its 500 ms deadline, released its session and returned the recorded expiry to a late append. Reusing the ID transcribed the same recording successfully. [Device receipts](devices.json.gz)

In a separate CUDA restart replay, the retired worker attempted to write its old output after its replacement took the same request ID. The old pipe was closed. The replacement returned 14, retained its own fixed grant and released it on stop. On Intel NPU and CPU the confirmed CPU route served the foreground request, the background CPU worker yielded after one of eight units, and the terminal NPU operation completed. [Isolation and hardware traces](devices.json.gz)

## Four concurrent models on CUDA

The control and candidate each ran four fresh services on one RTX 5060 Ti. Each start used the same releases, stage selections and grants for Qwen generation, Whisper streaming speech, BGE embedding and a two-class decision model. The input schedule offered six coincident requests of each role. The two four-start crossovers reversed the build assignment. GPU trials ran serially. Some runs overlapped host-side qualification. The table reports nearest-rank P95 from scheduled arrival through received output over 24 requests per role and build.

| Metric | Before | After |
| --- | ---: | ---: |
| ASR P95 | 37.84 ms | 36.61 ms |
| Generation P95 | 372.29 ms | 371.77 ms |
| Embedding P95 | 13.66 ms | 12.64 ms |
| Decision P95 | 14.00 ms | 12.18 ms |
| Generation throughput during active requests | 361.89 tok/s | 361.20 tok/s |

Both builds produced the expected outputs and met all 24 speech targets. At the candidate's decision P95, 7.66 ms elapsed before first dispatch, including 5.20 ms of the ASR encoder and 2.31 ms of embedding work. Variation in coincident arrival order and blocking device work affects latency. The final candidate start reached zero of five historical records across 416 comparable prior starts. [Raw GPU runs](four-models.json.gz) · [Per-start results, tails and historical references](four-model-report.json)

The independent short and long 0.8B MTP, 4B XPress and 8B DSpark panels reproduced all 388 frozen sequences. Zero of their twelve decode and client throughput rates reached the previous maxima. The Rust workspace passed 210 tests, and the build without default features passed 22. [Language rates](language.json) · [Raw sequences and activation receipts](language) · [Build digests and counts](summary.json)

The opaque pruned INT8 4B package also ran through the service, using its archived architecture, weights and operators. Six chat outputs and the top-128 next-token result matched the earlier replay. The median of the five warm chat requests was 317.59 ms in this start and 317.17 ms in the earlier start. [Opaque release results](pruned.json.gz) · [Previous replay](../continuation-ranking/pruned.json.gz)

## Reproduction

Use the same Rust toolchain and benchmark source for both builds. The control is `daefc2c` and the scheduler change is `4a62eaa`. Copy the updated `deadline_routes.rs` into a control checkout for the CPU comparison. The Python service benchmark accepts the path to either executable.

```sh
cargo build --release --locked -p muxrt --bin muxrt
taskset -c 12 cargo bench --locked -p dispatch --bench deadline_routes
taskset -c 12-15 python3 -m replays.benchmarks.scheduler_ticks.deadline_backlog "$BINARY" drain.json
python3 -m replays.benchmarks.decoder_contention.mixed \
  "$GENERATOR" "$WHISPER" "$EMBEDDING" "$WAV" "$WORKER" "$BINARY" mixed.json \
  --package-default --coincident-arrivals --response-target-ms 120 \
  --worker-cpus 0 1 2 3 4 5 6 7 --asr-outside-pool-mib
```

Run the GPU trials serially with the deployment and release revisions in the receipts. Set `MUXRT_COOPERATIVE_YIELD=1` for the mixed replay. The ASR memory partition comes from the installed release. [Frozen language panel driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/panel.py) · [Historical comparison](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/historical_rates.py)
