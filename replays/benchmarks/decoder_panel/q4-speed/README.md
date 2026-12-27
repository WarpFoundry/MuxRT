# Qwen4 single-GPU timing diagnostics

Build this standalone Rust client with `cargo build --locked` in this directory.
The input is the pinned set of random token IDs from the earlier speed panel.
Only prompt IDs are read. For accuracy use the Qwen4 [question panels](../questions/).

Record one arm at a time on an otherwise idle GPU. Start each arm with a fresh
process, keep it warm across all nine requests, then stop it before switching.
Set ROUND to 0 through 4 in order (up to 7 for eight pairs). On even rounds run
MuxRT first and on odd rounds run Flare first. Append successful files in actual
execution order to a new run.jsonl. Keep stderr, configuration, model identity
and separate GPU and host memory logs for each launch.

```sh
target/debug/q4-speed muxrt "$ROUND" "$HOST" "$DEPLOY_DIR" > "muxrt-$ROUND.jsonl"
# The independent Flare server must already be serving reference on loopback.
target/debug/q4-speed flare "$ROUND" "$PORT" > "flare-$ROUND.jsonl"
# After assembling all rounds in chronological order
target/debug/q4-speed report run.jsonl
```

Each launch has two warmups per length followed by one measured request per
length. The report checks the pinned prompts, warmups, arm order and arrival
times. It compares medians of request-to-first-ID and first-to-last-ID latency.
Throughput uses 15 intervals. Inspect differing sequences before interpreting
timing differences. The client uses stdio for MuxRT and HTTP SSE with top-one
log probabilities to recover Flare IDs. The two transports and observation
costs differ. These are client diagnostics only.

MuxRT records CUDA stream durations per chunk and decode step. Flare reports
prompt_ms from first forward submission to first token commit, including host
work. Comparing those two numbers directly cannot establish device parity.
The report leaves acceptance incomplete even when all client windows pass.
A matched device measurement, runtime configuration checks, quality and
resource evidence are still required by the [plan](../../../../docs/development-plan.md).
