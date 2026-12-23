# Streaming input and the next scheduled turn

A package's final runner can opt into a single command for an accepted chunk and one scheduled step. Its load response owns the capability. An existing package uses separate commands. A competing deadline also keeps the commands separate so the dispatcher can use the time the peer has left after appending. An input rejection preserves the sequence for retry. A step failure after acceptance releases the request. On worker loss the last acknowledged boundary and the unconfirmed input remain distinct.

The service regression checks both modes, malformed model output, request ID reuse and an unrelated live stream. The offline SDK recovered a committed checkpoint into a worker using the opposite input mode after the source had mutated its state and exited without a receipt. A late reply from a retired worker also arrived while the replacement was executing the same request ID. [Package interface](../../../../../docs/interfaces.md#cooperative-turn-after-streaming-input) · [Service regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/stream_input_turn.py) · [Offline recovery](../../../../../src/products/muxrt/tests/sdk_stream_recovery.rs) · [Late reply](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/runtime/delayed_worker_reply.py)

The starting revision was `7a75aab`. The initial controller screen used `e0bbc33`. The final controller uses the activation contract in `82017ea`. Every language trace has its own binary and content digest. Workspace tests passed (173), as did the offline SDK configuration (20).

## Cost of opting in

The final controller served the same receiver in both modes. Each client used A-B-B-A and B-A-A-B order, with eight warmups and 150 timed chunks of each size per start, on CPUs 0–7. Each response acknowledged a checksum and input sequence. Values are the medians of the four per-start medians in microseconds. The Rust client executable was identical in both arms.

| Payload | Python separate / combined, µs | Rust separate / combined, µs |
| --- | ---: | ---: |
| pcm_64k | 402.8 / 421.5 | 385.2 / 420.9 |
| array_16 | 42.1 / 33.9 | 38.9 / 31.8 |
| array_8192 | 1126.2 / 1379.9 | 998.2 / 953.7 |
| array_65536 | 8076.9 / 7946.1 | 6687.9 / 6475.4 |

The earlier automatic protocol screen compared two controller builds. It showed faster small-array input and slower 64 KB PCM in both client types. A separate two-by-two crossover also varied the worker. These timings include caller serialization, pipe transfer, CPU placement and worker work. The package can qualify its own request sizes before enabling the combined path. [Final timings](activation-cost.json.gz) · [Final medians](activation-median-us.json) · [Earlier crossovers](stream-cost.json.gz) · [Earlier medians](stream-median-us.json)

## Mixed GPU service

Generation, ASR, embedding and decision inference ran on a single RTX 5060 Ti with six coincident arrivals per role. Each role's nearest-rank P95 is its slowest request. All runs preserved the frozen stream, generation tokens, decision output, embedding tolerance and four fixed grants. The final test changed only the ASR package's runner capability between arms. The opted-in package exceeded three preceding archive records on one start and zero on its other start. Neither start matched all five. Each pair kept the same stage providers. Two additional journal-enabled starts checked the actual worker commands and were excluded from times.

| Metric | Original package, two starts | Opted-in ASR package, two starts | Best of 62 archived starts |
| --- | ---: | ---: | ---: |
| Speech P95 (ms) | 36.59 / 32.63 | 30.18 / 35.35 | 31.01 |
| Generation P95 (ms) | 373.34 / 371.72 | 365.80 / 372.42 | 367.23 |
| Embedding P95 (ms) | 11.45 / 9.92 | 10.77 / 8.94 | 7.29 |
| Decision P95 (ms) | 11.70 / 9.98 | 10.56 / 9.19 | 5.61 |
| Active generation (tok/s) | 362.60 / 362.49 | 364.99 / 361.84 | 364.80 |

In the instrumented starts, the original package used 6 separate input commands. The opted-in package used 6 combined commands and 0 separate input commands. The shared dispatcher preserved the same grant and completion rules. [Final measurements and queue attribution](qualified-mixed-summary.json) · [Final runs](qualified-mixed.json.gz) · [Instrumented starts](instrumented-mixed.json.gz) · [Historical record sources](frozen-records.json)

### Where peers waited

In the earlier automatic-protocol screen the slowest decision took 15.84 ms on one start. Of its 10.64 ms before first dispatch, 7.69 ms overlapped generation prefill and 2.87 ms overlapped embedding. The decision's own dispatch occupied 0.95 ms. On the second start its longest wait included 6.23 ms of speech encoding. Over all twelve screen starts, the largest overlap for the slowest decision was embedding on six starts, prefill on four and speech encoding on two. For embedding, prefill was the largest overlap on six starts. [Per-role counts](tail-blockers.json)

The split-encoder screen tried a boundary after layers 1, 2 or 3. Layer 1 beat the archive on speech P95, generation P95 and generation rate on one start, and cleared none on the other. A separate release could yield once before allocating a prefill cache. All three interleaved sessions reproduced 50 reference tensors each. This early yield fired once across its two ordinary starts and zero times in the two starts that also used the first-layer encoder boundary. Those results do not establish a production default.

The screened releases were temporary package copies. To reproduce a speech variant, change the existing package's `targets.cuda.worker_options.encoder_layer_boundary`. To reproduce the generation experiment, apply the recorded patch to the interactive-prefill package. Weights and kernel artifacts were shared by the copies. [Twelve screen starts](mixed.json.gz) · [Tail breakdown](mixed-summary.json) · [Prefill selection and code delta](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/evidence/stage-composition/worker-pipe/stream-turn/prefill-entry.diff.gz) · [State fidelity](entry-states.json)

## Frozen language requests

All 388 outputs across six GPU panels were token-identical. The final release reached 0 of 12 historical throughput records at the start of this campaign, and 0 of 12 when the earlier controller screen is also included. The 8B short panel uses the archived tile-128 release that set its earlier record. These single-request generation panels use no streaming input commands.

| Panel | Decode tok/s | Whole request tok/s | Decode vs previous high | Whole request vs previous high |
| --- | ---: | ---: | ---: | ---: |
| 08b-long | 365.43 | 348.69 | -0.445% | -0.875% |
| 08b-short | 371.45 | 333.90 | -0.348% | -0.796% |
| 4b-long | 124.07 | 118.96 | -0.507% | -0.496% |
| 4b-short | 249.05 | 218.41 | -0.404% | -0.415% |
| 8b-long | 111.88 | 105.05 | -0.313% | -0.312% |
| 8b-short | 216.33 | 187.15 | -0.462% | -0.512% |

[Matched historical rates](language-report.json) · [Both controllers](language-comparison.json) · [Final traces and receipts](language) · [Earlier screen](language-screen)

## Reproduction

From the repository root, build the CLI and the streaming SDK example before running the protocol regressions.

```sh
cargo build --release --locked --bin muxrt --example stream_input
python3 -m tests.runtime.stream_input_turn
python3 -m tests.runtime.delayed_worker_reply --binary target/release/muxrt
cargo test --locked -p muxrt --test sdk_stream_recovery
taskset -c 0-7 python3 -m replays.benchmarks.scheduler_ticks.stream_inputs \
  target/release/muxrt target/release/muxrt /tmp/stream-cost.json --control-separate --repeats 150
```

Append `--candidate-first` for the reversed order. The Rust client, mixed GPU driver, and frozen language protocol have separate entry points. [Rust client](../../../../benchmarks/scheduler_ticks/stream_client.rs) · [Four-task replay](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/decoder_contention/mixed.py) · [Language replay](../../plugin-boundaries/fixed-domain-admission/README.md#reproduction)
