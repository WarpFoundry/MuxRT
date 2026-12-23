# Framing numeric output from an isolated worker

The instance executor finds the first newline in each buffered worker reply with `memchr`. This crate was already in the locked dependency tree through the JSON parser. The parser still reads the original bytes, preserves following frames, and applies the command deadline when a partial reply stalls. Stage binding, worker messages, scheduler policy and model grants are the same in both binaries. [Worker pipe](../../../../../src/platform/crates/host/src/worker_pipe.rs) · [Read and write timeout tests](../../../../../src/products/muxrt/tests/sdk_worker_timeout.rs)

## Fixed CPU worker through the service

Each binary ran four fresh service starts on CPUs 10–13 with four warmups and 120 measured calls per output size per start. The worker returned a cached frame containing the requested number of integers or finite binary64 values. The client checked every returned value. Work is the elapsed time MuxRT attributes to the active request. Client time includes the service socket and Python decoding. Values below are pooled medians in microseconds, previous / updated. [Distributions by size](cpu-summary.json) · [Raw requests and executable identities](cpu.json.gz)

| Output | Values | Active work µs | Client µs |
| --- | ---: | ---: | ---: |
| integer | 16 | 9.79 / 9.76 | 41.13 / 40.54 |
| integer | 1536 | 34.04 / 30.92 | 111.08 / 108.34 |
| integer | 4096 | 76.25 / 58.66 | 231.30 / 221.35 |
| integer | 32768 | 451.81 / 417.46 | 1564.15 / 1541.12 |
| float | 16 | 10.41 / 10.83 | 44.12 / 47.53 |
| float | 1536 | 79.65 / 72.20 | 352.75 / 345.78 |
| float | 4096 | 195.79 / 177.53 | 871.97 / 849.87 |
| float | 32768 | 1708.49 / 1693.77 | 7086.41 / 7026.35 |

A separate counterbalanced run kept the controller fixed and the output precomputed. Each mode ran four starts with 100 measured requests per size per start. At 1,536 floats, encoding the reply in Python on each turn changed active work from 71.81 to 467.44 µs and client time from 345.42 to 747.60 µs. The cached mode isolates the cost of returning an already encoded frame. The per-turn mode includes JSON encoding but omits model computation. [Fixture and command options](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/stateless_outputs.py)

## Real model outputs

Across two starts per controller the CUDA embedding service produced all nine frozen response digests on all 1,620 timed requests. Each start used the same BGE revision, stage bindings, and fixed grant. For the original three-text request, client median went from 2.601 to 2.662 ms. For eight maximum-length texts it went from 15.480 to 15.469 ms. In an independent CUDA model, all 1,024 finite binary64 values preserved their bit patterns through HTTP and the standalone Rust SDK in both directions, including signed zero and subnormals. [Embedding requests](embedding.json.gz) · [Per-shape latencies](embedding-summary.json) · [Bit-pattern results](float-bits.json)

On the four-model GPU workload, each binary ran two independent starts, each with six simultaneous arrivals per role. Model identities, fixed grants, worker affinity and all output controls matched. The two controllers passed cancellation. Values below use all twelve arrivals per role per controller. The first updated start reached 0/5 individual records against 220 matched starts. [Mixed traces](mixed.json.gz) · [Wait and worker intervals](mixed-summary.json) · [Historical records](mixed-history.json)

| Controller | ASR P95 ms | Decision P95 ms | Embedding P95 ms | Generation P95 ms | Active generation tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| control | 38.03 | 13.93 | 13.68 | 373.75 | 361.81 |
| candidate | 35.75 | 12.14 | 13.59 | 371.11 | 361.96 |

The six isolated language panels covered 0.8B, 4B and 8B, long and short outputs. All 388 requests reproduced the frozen outputs. 0/12 throughput measurements reached their preceding highs. The panel runner checked release, bindings, device, CPU affinity and fixed grant against the previous activation. GPU workloads ran serially. The host also ran CPU and NPU checks during the campaign. [Language rates and individual records](language-report.json)

The Intel NPU denoiser matched its earlier SDK and service outputs. A launch short of 45 MiB left the other instance and its grant intact. On CUDA, a timed-out worker's retired result was 6. Its replacement returned 14 and then 18 and released its grant on stop. The Rust workspace passed 185 tests and the independent SDK configuration passed 20. The changed Rust source passed its formatting check. The workspace-wide format check listed twelve files identical to their pre-change revisions. [NPU execution](npu.json) · [Admission](npu-denial.json) · [CUDA replacement](replacement.json) · [Build identities](summary.json)

Reproduce the cached-frame comparison on a machine with the two release builds. Repeat with `--kind integer`, or use `--encode-each` to include Python encoding on every turn.

```sh
taskset -c 10-13 python3 -m replays.benchmarks.scheduler_ticks.stateless_outputs \
  "$PREVIOUS" "$UPDATED" frames.json --kind float --requests 120 --sizes 16 1536 4096 32768
```
