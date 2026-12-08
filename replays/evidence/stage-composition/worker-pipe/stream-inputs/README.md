# Streaming input through the Rust client and worker

A shared service already serialized the initial cooperative OPEN directly from the request. The subsequent INPUT command built an intermediate JSON tree for every appended chunk. The Rust service client also built a second tree on submit and append. The updated interfaces serialize borrowed data into the existing buffered writers. The worker still acknowledges the append before the executor advances the session. Deadlines, cancellation and retry retain their original boundaries. Journal records for INPUT carry the operation and session ID.

## Measured input cost

Four independent starts per experiment ran control, candidate, candidate and control on CPU cores 0–7. A CPU worker consumed ordered chunks and acknowledged each sequence with a checksum. Each size supplied eight warmups and 40 timed requests per start, including one terminal input. The Python socket trial changes the service alone. The Rust trial changes both the client and service. The Rust client alternates between ordinary append and a 100 ms soft target. Times cover the caller's append through receipt of the validated response, including transport, worker execution and the existing INPUT/TICK round trips.

| Payload | Python control / candidate median, ms | Rust control / candidate median, ms | Rust control / candidate P95, ms |
| --- | ---: | ---: | ---: |
| 64,000 bytes of PCM as base64 | 0.936 / 0.716 | 0.481 / 0.443 | 1.093 / 1.066 |
| 16 integers | 0.516 / 0.056 | 0.050 / 0.050 | 0.079 / 0.073 |
| 8,192 integers | 1.194 / 1.061 | 0.994 / 0.902 | 1.525 / 1.470 |
| 65,536 integers | 8.474 / 7.985 | 7.264 / 6.484 | 7.957 / 6.962 |

The large-array median improved in both candidate starts for both clients. At 16 integers the two Python control starts had medians of 55 and 1,206 microseconds. This crossover cannot attribute the small-input difference to serialization. The timings describe complete socket requests, including host scheduling.

## Four-model contention

The same GPU, worker packages, audio chunks, verification widths, fixed grants and 120 ms audio target were used in four starts. Each condition supplied 12 arrivals per role. All audio deadlines were met. Audio partials, final token IDs, generated sequences, decision outputs and embedding vectors agreed with the archived control. For 12 observations per role nearest-rank P95 equals the maximum.

| Condition | Generation, active tok/s | ASR P95, ms | Embedding P95, ms | Decision P95, ms | Generation P95, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control | 336.34 | 58.51 | 20.28 | 12.48 | 411.24 |
| Borrowed input | 337.24 | 57.47 | 14.42 | 14.54 | 417.85 |

The slowest candidate audio response spent 7.86 ms queued before first dispatch and 47.35 ms in ASR dispatches, with 0.14 ms between turns. For the slowest decision its initial queue was 10.06 ms and the remaining service time was 1.01 ms. The measurements support the large-array change. They do not establish a general improvement in multi-model tail latency. [Service digests, per-start statistics and timing decomposition](summary.json) · [Raw CPU and GPU trials](trials.json.gz)

## Reproduction

From the project root, run the CPU socket trial with two service executables. For Rust, compile the same benchmark client against each revision. The example can be built in a disposable checkout by placing the client source at `src/products/muxrt/examples/stream_client.rs` and running `cargo build --release -p muxrt --example stream_client`. The executable uses only the public client API. Pass both client executables to the same harness.

```sh
taskset -c 0-7 python3 -m replays.benchmarks.scheduler_ticks.stream_inputs \
  "$CONTROL_SERVICE" "$CANDIDATE_SERVICE" "$PYTHON_OUTPUT"
taskset -c 0-7 python3 -m replays.benchmarks.scheduler_ticks.stream_inputs \
  "$CONTROL_SERVICE" "$CANDIDATE_SERVICE" "$RUST_OUTPUT" --clients "$CONTROL_CLIENT" "$CANDIDATE_CLIENT"
```

The GPU trial follows the [coincident four-model protocol](../../mixed/session-slots/README.md), with the same four packages and the session-aware dispatcher as its control.
