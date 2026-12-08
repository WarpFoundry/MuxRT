# CPU cost of a cooperative scheduler tick

This fixture runs one warm request at a time. Each step records a monotonic timestamp inside a no-op Python model. Three paths exercise the same step in process, through the isolated Python worker protocol, and through the release service's Unix socket and Rust scheduler. The service starts its model before timing. Each role discards its first request.

```sh
python3 replays/benchmarks/scheduler_ticks/benchmark.py \
  --muxrt target/release/muxrt --output /tmp/ticks.json
```

The default workload is 29 measured requests of 28 steps. The recorded run observed median inter-tick intervals of 0.13 µs, 11.35 µs and 16.98 µs respectively. The complete service request took 0.61 ms at the median. This CPU-only run isolates host scheduling and IPC under a single-model, single-request workload. GPU synchronization, tensor copies and contention between requests need separate measurements. [Recorded samples](../../evidence/scheduler-tick-latency.json)
