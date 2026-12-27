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

## Aligning GPU activity with client observations on Linux

Use a separate diagnostic run. Build the existing CUDA 13
[activity tracer](../../native_stock/kernel_trace.cpp) with the CUPTI include
and library paths for your installation. Create a new private TRACE_DIR for
each process launch. Set the three environment variables below for the server
process only (for MuxRT the client launches the server).

```sh
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_INCLUDE" \
    ../../native_stock/kernel_trace.cpp "$CUPTI_LIB/libcupti.so.13" \
    -Wl,-rpath,"$CUPTI_LIB" -o "$TRACE_DIR/kernel-trace.so"
CUDA_INJECTION64_PATH="$TRACE_DIR/kernel-trace.so" \
    MUXRT_TRACE_MEMORY=1 MUXRT_TRACE_DIR="$TRACE_DIR" \
    target/debug/q4-speed muxrt 0 "$HOST" "$DEPLOY_DIR" > "$TRACE_DIR/arm.jsonl"
target/debug/q4-speed device "$TRACE_DIR/arm.jsonl" "$TRACE_DIR/$WORKER_PID.tsv" 993280
```

The trace and client use CLOCK_MONOTONIC. The analyzer processes all three
measured requests, excludes warmup and sorts out-of-order activity buffers.
For MuxRT, each chunk copies 248,320 FP32 logits to the host. The last
prefill copy finishes the device window. There must also be one matching
copy per subsequent token between successive client receipts. The report
separates the span from the union of busy intervals and counts early
activities after the output copy. These can include decode work started
before the client received the first ID.

For Flare, inspect the deployed graph and trace before choosing an output
transfer size. Use this analyzer only if there is an independently identified
unique result copy for each generated token. A byte count selected to make
the command succeed is insufficient. If output is host mapped or transfer
boundaries cannot be established, leave device parity unverified. Keep the
raw traces and capture logs. Instrumented timings do not replace the
uninstrumented client latency run.
