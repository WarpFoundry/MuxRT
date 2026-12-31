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
log probabilities to recover Flare IDs. Both engines must return 16 finite
nonpositive greedy log probabilities. MuxRT scores the unfiltered logits
before sampling. Historical traces without scores can be inspected with
`check-trace` but cannot enter a new report. The two transports and observation
costs differ. These are client diagnostics only.

MuxRT records CUDA stream durations per chunk and decode step. Flare reports
prompt_ms from first forward submission to first token commit, including host
work. Comparing those two numbers directly cannot establish device parity.
The report leaves acceptance incomplete even when all client windows pass.
A matched device measurement, runtime configuration checks, quality and
resource evidence are still required by the [plan](../../../../docs/development-plan.md).


### Reference settings and counters

Strict Flare timing and question runs use the same
[reference check](../questions/reference.jq). Install jq on PATH for
strict Flare timing or its unit tests. The speed CLI embeds the filter
at build time. MuxRT inference and the MuxRT timing client do not call jq.

The clients inspect the selected model profile, neutral sampling defaults,
draft limit and all seven Flare sampling clamp counters before and after
the arm or panel. Each check runs outside the measured requests. Previous
clamps are allowed. Any counter change, reset visible in the snapshots,
missing metric or profile drift rejects the entire capture. Successful
runs write the verified snapshot to stderr. Keep it with the service logs.
Compare max_model_len with the actual MuxRT context separately. The checks
cannot prove absence of a change that was reversed between snapshots.
Diagnostic sampling runs remain excluded from strict reports.

### Locally exported Flare cores

Use a separate run directory for a verified local export. Run
`q4-speed local-flare ROUND PORT` for the reference arm with the same
MuxRT commands, warmups and ordering as above. Use `local-report run.jsonl`
or `local-device-report pairs.tsv` for the corresponding comparison.
These commands require root `Qwen4-35B-A3B-FP4-Local` and context 2048
on the live reference. Verify the MuxRT deployment uses 2048 as well.
Keep the publisher, signature checks, calibration audit and engine logs
with each run. A matching service profile alone cannot verify the weights.

A top-one score list can name a different token tied with the emitted ID.
The local arm requests and records five scores per step while retaining
top-k 1 for sampling. Capture and replay require the actual ID in that
list with a score equal to its maximum. Keep the emitted ID even on ties.
Reporting five scores adds transport and observation costs.

The local client applies the same greedy sampling, score, cache, draft
and counter checks as the NVIDIA client. It labels every reference row
`local-flare`. Neither report accepts mixed reference profiles. Local
comparisons remain diagnostic and cannot establish release parity.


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
target/debug/q4-speed device "$TRACE_DIR/arm.jsonl" "$TRACE_DIR/$WORKER_PID.tsv" 4096
```

With CUDA_INJECTION64_PATH and MUXRT_TRACE_DIR set, the MuxRT host
allows up to five seconds for normal worker exit after it closes
the input pipe. This gives the tracer time to flush partially filled
buffers at exit. Shutdown falls outside the request timing windows.
Always run the device analyzer to reject incomplete captures.

The trace and client use CLOCK_MONOTONIC. The analyzer processes all three
measured requests, excludes warmup and sorts out-of-order activity buffers.
For MuxRT, use 4096 for compact greedy output or 993280 for a full row
of 248,320 FP32 logits. Only the final prefill grant reads out a result.
The compact path may also copy the full row for serial scoring when the
FP32 rounding is uncertain. The device window includes that copy and
`full_score_fallbacks` counts these cases across the request. Use
`device-legacy` for archived traces with one readout per grant.
The paired report requires one MuxRT readout mode across all rounds. There must also be one matching
copy per subsequent token between successive client receipts. The report
separates the span from the union of busy intervals and counts early
activities after the output copy. These can include decode work started
before the client received the first ID.



For Flare the [pinned deployment](../../../evidence/graph-checkpoint/qwen4-fp4-local/deployment.json)
has four completion slots per frame, even for one active request. The predicted
device-copy pattern comes from Hyperflare 22853e7, in
`helios/src/execution/manifest.rs` (completion_bytes, MAX_TOP_LOGPROBS) and
`helios/src/execution/transport.rs` (resolve uploads and pitched readback).
Each scored step would transfer 4 × 24 × 8 = 768 bytes of completion records
followed by 4 × 8 × (2 + 2 × 20) × 4 = 5,376 bytes of scores. The transport
reserves a width of 20 for this buffer even when requesting one score.
The analyzer requires both markers in order and ends the interval at the
score transfer. This is a prediction to check against the running binary.
Inspect the actual graph launches and transfers before interpreting any
measurement. Mapped host outputs, split copies, additional frames or
ambiguous boundaries leave the comparison unverified.

The local GB206 deployment has a single request slot and a single token
slot. On Flare 0.7.8 CUPTI showed a 184-byte download followed by a
168-byte score copy for each scored token. The sizes agree with
[batched completion and readiness downloads](https://github.com/NVIDIA/hyperflare-inference/blob/v0.7.8/helios/src/execution/transport.rs#L2135-L2216)
of (17 + 6) int64 fields and a pitched copy of (2 + 2 × 20) int32 fields.
The separate 136-byte copy seen once per request does not identify
individual tokens. Use `local-device-report` with these traces. The
analyzer rejects missing, duplicate and out-of-interval markers. It
cannot infer the semantic role of a transfer from its size alone.


For the paired diagnostic, create pairs.tsv in chronological order, one row
per arm with two tab-separated paths to its client JSONL and worker TSV.
Use absolute paths and one uninterrupted boot. Keep the raw captures and
stderr logs. Use the same alternating order as the client comparison.

```sh
target/debug/q4-speed device "$FLARE_ARM" "$FLARE_TRACE" 5376
target/debug/q4-speed device-report pairs.tsv > device-report.json
bash check-device.sh target/debug/q4-speed
```

The last command uses synthetic tracks only. The report takes the median
of the observed span at each length and computes prompt tokens per second
over that span. It validates request order, prompt IDs, scores and timing.
Instrumented timings do not replace uninstrumented client measurements or
establish identical runtime configurations.

## Process memory and disk counters

Build the Linux observer from this directory using a C++17 compiler and
nlohmann/json headers. Run it in a second shell as soon as each server
starts. ROOT_PID is the process that owns the tested service and its children.
Use the same GPU UUID and sampling procedure for each arm.

```sh
c++ -std=c++17 -O2 -I../../../../src/plugins/devices/cuda/native/include \
    resources.cpp -ldl -o "$WORK/resources"
"$WORK/resources" "$ROOT_PID" "$GPU_UUID" > "$WORK/resources.jsonl"
jq -s '{samples:length, incomplete:map(select(.rss==null))|length, peak_sampled_rss:map(.rss)|max,
        peak_sampled_vram:map(.vram)|max, peak_sampled_swap:map(.swap)|max}' \
    "$WORK/resources.jsonl"
```

The observer uses NVML and Linux procfs without creating a CUDA context.
It samples at roughly 250 ms intervals until the root exits. Keep the raw
timestamps, PID and start ticks for attribution. Memory and I/O counters
are bytes. RSS totals can double count shared pages and exclude unmapped
filesystem cache. Sampled peaks can miss short allocations. Each process
also has its own peak RSS, logical read count (rchar) and storage reads
(read_bytes). Compare deltas for the same live PID and start ticks. Do not
sum child and parent I/O after child exit. Verify that the measured worker
is present and its VRAM is reported before interpreting results.

If a process disappears or a counter cannot be read, the row retains the
available per-process values, records the affected PID in `missing` and
leaves aggregate fields null. Inspect incomplete samples and timestamp
gaps. A maximum over available rows can underestimate the peak.

### When the signed core clamps sampling

Strict Qwen4 timing and question runs request top-k 1, top-p 1 and
temperature 1 from Flare. This keeps only the highest-scoring candidate
without rescaling logits. [Helios validates positive temperatures](https://github.com/NVIDIA/hyperflare-inference/blob/22853e7540442a10958619f8ce3394e18d464ea2/helios/src/model.rs#L263-L275).
MuxRT uses its native greedy mode. Both Flare clients check the returned
ID and score against the top entry and reject changes to clamp counters.

The `flare` command checks the model identity, sampling limits, concurrency
and draft limit before issuing timed requests. On the pinned 0.7.8 core it
rejects the run. After an explicitly authorized diagnostic launch, use
`q4-speed probe-flare 0 "$PORT"` for a separate trace with temperature 0.7,
top-k 20, top-p 0.95 and seed 0. The engine label is `probe-flare`.
Paired reports reject this label. Requesting a greedy configuration without
checking the server can silently produce sampled completions.

For an unmatched local comparison retain a single warm process per engine.
Start Flare separately, collect the five rounds, then stop it before
launching MuxRT. Each round still repeats the six warmups. The diagnostic
report verifies the prompt IDs and uses only the remaining three requests.
The service processes and the order differ from the release protocol.

```sh
for round in 0 1 2 3 4; do
  target/release/q4-speed probe-flare "$round" "$PORT"
done > flare-probe.jsonl
# Stop Flare and wait for the GPU to be free.
target/release/q4-speed probe-muxrt 5 "$HOST" "$DEPLOY_DIR" > muxrt-probe.jsonl
bash probe-report.sh flare-probe.jsonl muxrt-probe.jsonl
```

### Request-level Linux pressure counters

Set `MUXRT_PROBE_SCOPE=1` only with `probe-muxrt` in a dedicated
cgroup v2 scope. The Rust client samples before the request timer
starts and after it stops. No model or worker changes are needed.

```sh
systemd-run --user --scope --quiet -p MemoryMax=18G -p MemorySwapMax=512M \
    env MUXRT_PROBE_SCOPE=1 "$CLIENT" probe-muxrt 5 "$HOST" "$DEPLOYMENT" >run.jsonl
```

Each row adds `scope.before` and `scope.after`. The client reads
memory.stat, CPU usage and cumulative CPU, memory and I/O pressure
from the scope. Stall totals are microseconds with at least one task
waiting. They can overlap each other and GPU work. Current memory and
swap counts and anonymous and file-backed memory are bytes. Page
scans, refaults and major faults are counts. The kernel can batch updates.

Process read counters sum /proc/PID/io across direct scope members,
including the client. They are comparable only with stable membership.
`read_bytes` counts storage reads charged to processes, including
read-ahead. `rchar` includes cached reads and pipes. Neither identifies
a particular tensor. The client stores no PID or cgroup path. Use a
dedicated transient scope with readable counters and no unrelated work.
Unreadable or exited processes increment `missing_io` and make both process sums null. Other collection errors fail the opt-in diagnostic. Normal runs omit these fields.
