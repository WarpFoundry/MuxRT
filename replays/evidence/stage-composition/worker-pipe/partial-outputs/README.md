# Ownership of partial outputs at an input boundary

The worker publishes a model-defined JSON update with its next input boundary. The executor decodes scheduling fields and transfers the parsed update to the dispatcher. The dispatcher publishes the same value after any requested checkpoint settles. For a verified export or restore, the worker command borrows the partial update while writing the existing ABI frame. The worker still verifies the input sequence and value.

## Service latency

A CPU protocol fixture prebuilt each reply, so the timed path includes worker transport, scheduling, socket delivery and client JSON decoding. Each arm made four independent starts. Each start sent 24 timed appends per size after four warmups and checked every returned element and sequence. Every start also tested saved and underfunded checkpoints. Hosts and clients used CPUs 12–19. [Benchmark](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/scheduler_ticks/partial_outputs.py)

| Output elements | Plain before → after, median µs | Checkpoint before → after, median µs |
| ---: | ---: | ---: |
| 16 | 44.23 → 44.29 | 96.70 → 98.51 |
| 4,096 | 332.92 → 233.59 | 649.82 → 510.75 |
| 65,536 | 5,982.12 → 3,220.63 | 11,145.49 → 9,024.20 |

The plain comparison isolates commit `c7f71cf` against its predecessor. The checkpoint comparison starts with `c7f71cf` already applied and measures the additional borrowed-frame change. The 16-element case showed no latency gain. [Plain samples and binary identities](plain.json.gz) · [Checkpoint samples and binary identities](checkpoint.json.gz)

## Physical NPU recovery

Two independently addressable instances of the same staged diffusion package ran on the Intel NPU. The service retained two input boundaries, rejected a one-byte checkpoint allowance, reaped the failed worker and completed both an in-flight and a waiting request. The healthy peer continued to produce its isolated output. No request owners remained after completion. The direct SDK recovered at sequence 1 using a 353-byte checkpoint with a ten-byte model payload. Both service and SDK runs advanced the NPU driver busy counter. [Device evidence](npu-recovery.json) · [Service failure fixture](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/integration/service_stream_checkpoints.py) · [SDK recovery example](../../../../../src/products/muxrt/examples/recover_input.rs)

## Simultaneous GPU requests

The service replayed generation, speech recognition, embedding and decision requests arriving together on one GPU, with 12 requests per role and arm. It compared `c7f71cf` with the preceding controller using identical model packages. Tokens, audio partials, final transcript, vectors, decisions and fixed grants matched. Both arms met all 120 ms audio targets and passed cancellation checks. The measured ASR P95 changed from 59.44 to 53.82 ms, decision from 16.28 to 13.35 ms and embedding from 17.56 to 17.63 ms. Active generation throughput changed from 351.06 to 351.48 tok/s. Arrival jitter and overlapping device work contribute to these numbers. [Mixed workload](mixed.json.gz) · [Per-start comparison](mixed-summary.json)

## Frozen language requests

The partial-output controller at `c7f71cf` ran the existing 0.8B, 4B and 8B deployments with their original short and long policies. All 388 output sequences matched. 1 of 12 rates reached their matched archived high. The largest shortfall was 0.25% on 08b-short (decode_tok_s). The separate checkpoint-frame change was exercised with the protected-stream fixture and physical NPU recovery above. [Six-panel report](suite-report.json) · [Traces and activation receipts](suite)
