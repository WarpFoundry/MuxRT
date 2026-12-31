# Installed decoder panel

Measure a trusted decoder bundle from the repository root. The Rust client starts
the installed executable directly. It does not link a reference engine. Use a
bundle built from a checkpoint with weight auditing enabled. The client checks
the host, probe, deployment, worker, manifest and packed weights before launch.
These checks identify local inputs. They do not authenticate the publisher.

For the Qwen3.5 panel, [rebuild the questions](questions/) from the original test split and tokenizer. Use questions.json for historical comparisons. Keep holdout.json separate.

## Check an installed graph pair

Use a trusted AxonMill paired export and its original build report. To
compare the ordinary single-directory export too, append its directory
and report to the command. Use the same checkpoint and execution settings.

```sh
bash replays/benchmarks/decoder_panel/check-installed-graphs.sh \
    "$HOST" paired paired.json single single.json >continuation.json
```

The check verifies the three file hashes per directory and inspects the
imported execution options. It compares uninterrupted generation with
1 + 7 + 8 token continuations for input lengths 16, 128, 512, 513 and 1009.
Worker hashes, output IDs, scores and positions must agree across imports.
Model labels may differ because they come from directory names. Defaults
are allowed for installation checks only. Timing qualification still
requires an explicit schedule in the sequential graph runner.

Set BUNDLE to the absolute path of the decoder and PANEL to the uncompressed
quality panel. PANEL contains a tokenizer SHA-256 in `tokenizer`, a letter-to-ID
map in `letters` and an ordered `rows` array with `tokens` and `answer` for
each question. The historical comparison requires the [prefixed MMLU-Pro
subset](../../evidence/agent-mix/channel/README.md#quality). Only the labels and
panel fingerprint are redistributed. The fixed timing fixture stores synthetic
IDs in the original serialized order from the archived seed 2901.

```sh
set -eu
bench=replays/benchmarks/decoder_panel
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
gzip -dc "$bench/timing.json.gz" > "$work/timing.json"
MUXRT_CACHE="$work/cache" cargo run --locked --release -p muxrt --features native-text \
  --example decoder_panel -- "$BUNDLE" "$work/timing.json" "$PANEL" > "$work/native.json"
bash "$bench/compare.sh" "$work/native.json"
```

For each of two process launches, prewarm with six requests and record 24
requests cycling through 16, 128 and 512 prompt IDs. Measure from the first
pipe write to receipt of the first complete response line. Resume the same
session for 15 more tokens and time through delivery of the final line.
The first token must match the first element of the final sequence.
A separate process answers each question in both directions. Disagreement
aborts the capture.

The comparison uses archived peer samples and independently recomputes
medians and correct answers. Row numbers start at zero. The two native launches
are consecutive, with no live peer between them. No memory sampling takes
place. Use this report for regression diagnosis only. Release qualification
requires fresh alternating runs, matched settings and memory measurements.

Run `bash quality.sh --scores HOST CHECKPOINT QUESTIONS` to include the
greedy log probability of every selected ID. The replay fails on a score
change between request orders, including when the winning ID stays the
same. Omit the flag for ID-only workers. The regression check validates
score completeness when present and compares answer retention.
Compare two quality.sh reports from the same labeled panel with
`jq -es -f replays/benchmarks/decoder_panel/quality-regression.jq reference.json candidate.json`.
The command rejects missing or reordered questions, invalid candidate choices
and losses on previously correct questions, even when the total improves.
It assumes trusted scoring reports and does not verify engine settings.

Use `bash replays/benchmarks/decoder_panel/catalog.sh HOST CHECKPOINT_A CHECKPOINT_B`
with two different model names on one GPU. Both must support input IDs 16–31
and a 1024-token context. The test checks isolated generation, joint submission,
a rejected token alongside a valid request, and reverse-order replay on one
catalog. It does not measure concurrent kernel execution.

Run `bash replays/benchmarks/decoder_panel/graph-pair.sh PT2_BUNDLE ONNX_BUNDLE`
after independently packaging each export of a checkpoint. This test targets
the same native host, worker, tokenizer and packed weights with a capacity
of at least 528 tokens. It checks the first partial reply and the completed
sequence after a continuation for each prompt. Synthetic IDs test consistency
across sources, not answer quality or latency.

### Shared-service lifetime

On a dedicated Linux CUDA test host with a C++17 compiler, nlohmann/json,
jq, pgrep and nvidia-smi, run the installed runtime with two different
checkpoint names. IDs 16–63 must be valid. The script creates a private
catalog with 1024 tokens and two slots per model. It deletes the test
imports and cache at exit.

```sh
bash replays/benchmarks/decoder_panel/lifecycle.sh HOST CHECKPOINT_A CHECKPOINT_B 2000 > lifetime.json
```

The client disconnects after a committed token and expects the abandoned
worker session to leave the owner list within one second of finishing the
sibling request. This is a local regression timeout. Each subsequent cycle
alternates explicit cancellation between models, submits a sibling, waits
for cancellation, reuses the ID and checks both sequences and resource owners.
The memory samples cover only worker processes and may miss transient peaks.
Run performance measurements separately.

Append `--isolated` after the cycle count to check routing against independent
runs. Both checkpoints receive IDs 16–31. Each model first runs alone and
must return 16 IDs distinct as a sequence from the other model. The client
then checks every shared-service result against its own isolated sequence,
including the initial request and the surviving and retried requests. The
report includes the input, model order and both isolated sequences. If both
models return the same sequence, this prompt cannot test routing and the
probe fails. Without this option each route uses its own prompt and the
first shared-service response supplies the comparison sequence.

Use `--resume` in place of `--isolated` for workers supporting
[`more_generation`](../../../docs/model-packages.md#native-autoregressive-runner).
The probe also parks both routes and cancels each in turn before starting
the timed loop. It rejects late, out-of-order and oversized appends, resumes
the surviving request twice, and compares both it and a replacement request
with the isolated sequences. The report records the cancelled routes and
segment sizes separately from the timed cycles.

For a single imported checkpoint with 1024 context positions run
`bash check-resume.sh HOST DEPLOY_DIR` here. Append `--scores` when the
worker supports greedy log probabilities. The probe checks cumulative
outputs and KV positions after 1 and 8 IDs, then compares all 16 IDs
against continuous generation. Inputs cover 16, 128, 512, 513 and 1009
tokens. The last case fills the context exactly.

To test several imports, run `bash check-resume-matrix.sh HOST NEW_DIR
DEPLOY_A DEPLOY_B --scores DEPLOY_C`. All deployments after `--scores`
must support greedy scores. The script creates a private worker cache,
removes it between models and writes one numbered report per deployment.
Run `bash test-resume.sh` to exercise the result checks without a GPU.

### Prefill device intervals

`bash replays/benchmarks/decoder_panel/device.sh HOST CHECKPOINT SAMPLES_JSON`
replays the 30 prompts in the Hyperflare sample format. Each request asks for
one greedy ID. With MUXRT_MEASURE_WORKER_STEPS=1, the dense and hybrid CUDA
providers place two reusable events around a forward on the submission stream.
The reported interval includes launch gaps, readout and transfers in that
forward. It excludes the subsequent host commit and sampler. It measures
elapsed stream time, not a sum of kernel durations. The extra synchronization
is confined to profiling. Keep it off when measuring service latency.

The script verifies identical results without profiling and sums the measured
prefill chunks for each request. Use prompts valid for the checkpoint's tokenizer.
Pass `--sample-memory` before the optional `--base-only` to run a third,
uninstrumented pass with GPU process sampling every 10 ms. The worker must
be unique under the private deployment cache and reproduce all 30 results.
The reported maximum is a sampled lower bound on peak worker memory.

### Paired loopback diagnostic
The peer must expose the temperature, top_k and top_p clamp counters on
`/metrics`. The local adapter selects the native greedy path. The peer uses
temperature 1, top_k 1 and top_p 1 because the tested server disallows zero
temperature and the unmodified recipe fixes top_k at 20. Use a dedicated
top_k 1 development fixture. Reject a change in any clamp counter. Request
one top log probability and check every selected score against the maximum.
A different ID with exactly the same maximum is recorded as a tie. Answer
checks always use the ID actually returned. The local top score is the
worker's scored argmax, independently covered by the CUDA regression.
ID-only or unverified historical reports cannot pass the new checks.


The optional standalone probe uses only the Go standard library. It is
outside the runtime, builder and normal build. Use an isolated local GPU.
Start the independent peer on loopback as model `reference`, or use
`self` to compare two separate MuxRT processes. DEPLOY points to the
imported deploy.json and NAME is the local model identifier. POINTS is
the frozen samples.json and QUESTIONS is the prepared 384-question file.

```sh
go test loopback.go loopback_test.go
go build -o "$WORK/pair" loopback.go
"$WORK/pair" "$HOST" "$DEPLOY" "$NAME" "$PORT" "$POINTS" timing "$TOKENIZER" > "$WORK/time.json"
"$WORK/pair" "$HOST" "$DEPLOY" "$NAME" "$PORT" "$QUESTIONS" quality "$TOKENIZER" > "$WORK/answers.json"
```

The probe alternates request order per prompt, with one active request.
It rejects incomplete streams, grouped IDs and incorrect usage. Timing
starts before HTTP POST and records each SSE data line. Drop the first
six requests per server, then take medians per length for arrival_ns[0]
and arrival_ns[15] minus arrival_ns[0]. Quality requests use one generated
ID and repeat in reverse order. Compare each local and peer ID with answer.
The report identifies the input by SHA-256. Verify both deployments and
precision settings independently before interpreting results.

The local adapter requests `return_logprobs` from the native greedy worker.
Both services must return a numeric log probability with every token ID.
The probe checks local deltas against the final sequence and records both
sides. Older ID-only captures are historical diagnostics and fail the
current verifier. Set TOKENIZER to the graph checkpoint tokenizer.json.
The adapter decodes ByteLevel BPE as the IDs arrive and sends text in
separate events. The client reconstructs both streams from their own IDs,
checks final text equality and requires zero cached tokens in usage. The
local adapter declares zero because its requests open independent sessions
with no shared prefix cache. The peer must report this in its usage event.
Added tokens use their literal UTF-8 content. The special `<|endoftext|>`
marker contributes no display text under the peer's ignore-EOS policy.
Its ID, arrival time and score still count toward the full generation.
Unknown IDs, conflicting token definitions and other decoders fail. The
optional invocation without TOKENIZER remains diagnostic only. Acceptance
requires the recorded decoder digest to match both input panels. Transport
metadata can differ. The local HTTP adapter is test-only.

Run `./paired.sh --require-reverse PROMPTS LABELS FIRST REPEAT QUALITY` on two timing
captures and one quality capture for **each** frontend. It checks the
panel digests, order, complete arrival sequences, repeated IDs, per-bucket
latencies and question-level losses. New paired runs require reverse
answers and scores for both engines. The report lists changed question IDs
and timing cases in `score_drift`. The graph comparison also reports
`cross_timing_drift` between the two first timing passes. Any change in
these scores fails the quality check.
Omit the flag only to replay historical files without reverse scores.
A slower median or a single lost
answer returns nonzero even if aggregate accuracy improves. The numeric
peer port must be the same in all three runs. A self test cannot qualify.
A passing report covers those measured properties only. Verify the peer
process, precision, serving boundary, memory and deployment identities
separately. Use `./test-paired.sh` to exercise failure cases without CUDA.

For a paired graph check, collect first.json, repeat.json, quality.json and
device.json independently in each frontend directory. Run

    ./paired-graphs.sh "$PROMPTS" "$QUESTIONS" "$PT2_DIR" "$ONNX_DIR" "$SOURCE"

The source JSON contains panel_sha256 (SHA-256 of the labels file) and an
ordered samples array with id and token from the unoptimized reference.
Every correct answer from either the source or peer must be preserved.

The command recomputes medians from samples, rejects repeated timing files,
checks IDs across exports and device traces, and compares every answer.
Exit 1 with a JSON report means a timing or quality threshold failed.
Missing reports or invalid traces are errors. This comparison does not
certify memory use, peer configuration, or multi-session isolation.

### Check the first continuation against a fresh prefill

```sh
bash check-continuation.sh "$HOST" "$DEPLOY_DIR" "$QUESTIONS" "$TOKENIZER" > "$WORK/next.json"
```

Use an imported deployment directory and its original tokenizer. Every
prompt must have room for two more tokens and must generate both. The
first pass requests two greedy IDs with their log probabilities. The
second pass appends the first returned ID to the original prompt and
asks for one ID in a fresh process. Compare the second ID and its score
with this recomputation. The report retains the first ID and score for
checking against a separate labelled run. No expected answer enters the
requests. Differences are reported as data. A successful exit indicates
complete captures, with no implication of numerical equality.
### Cross-check quality in adjacent requests

Use two independent deployments from the same model and tokenizer. Keep
both loaded only during this diagnostic. The client sends one request at a
time. For each question it asks one deployment, the peer twice and then the
other deployment. It alternates the first deployment by question and swaps
the order on the reverse pass. Each peer sample comes from its own HTTP call.

```sh
"$WORK/pair" "$HOST" "$DEPLOY" "$NAME" "$PORT" "$QUESTIONS" cross "$TOKENIZER" \
  "$SECOND_DEPLOY" "$SECOND_NAME" > "$WORK/cross.json"
jq -es --arg hash "$(sha256sum <"$QUESTIONS" | cut -d' ' -f1)" \
  -f cross.jq "$QUESTIONS" "$WORK/cross.json"
```

For each field, forward and reverse list differences between deployments
in the same pass. first_arm and second_arm list changes across passes for
one deployment. The peer fields compare the corresponding independent
peer replies. lost lists questions missed in every local attempt and
answered correctly at least once by the peer. Inspect all changes even
when lost is empty. This capture cannot substitute for either quality
report or provide timing or memory measurements.

### CUDA memory diagnostics

Run a separate untimed pass with matching Linux x86-64 CUDA 13 and CUPTI
headers and libraries. Keep process logs private because they contain addresses.

    g++ -std=c++17 -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI/include" \
        memory.cpp -L"$CUPTI/lib" -Wl,-rpath,"$CUPTI/lib" -l:libcupti.so.13 -o "$WORK/memory.so"
    CUDA_INJECTION64_PATH="$WORK/memory.so" "$HOST" stream "$DEPLOY" --reuse \
        < "$REQUESTS" > "$WORK/replies" 2> "$WORK/worker.log"
    awk -v MODE=pool -f memory.awk "$WORK/worker.log"

Set the same environment variable on the independent peer before starting it.
After graceful shutdown use MODE=vmm on its own log. Use one process per
trace. Compare all output IDs against a run without instrumentation.
The pool mode measures live device allocations reported by MEMORY2 in
timestamp order, including temporary reservations. It excludes context,
static module data, pinned host memory and idle pool backing. The VMM mode
is for a peer using only device-zero physical handles and full unmaps.
It counts each handle once across aliases until both the handle and
all its mappings are released. MEMORY2 can omit VMM creates or count
aliases. Mixed allocators and multi-GPU traces are outside this probe's
scope. Report process memory separately. Neither counter is a process
residency peak. Run test-memory.sh to check the accounting.

### Diagnose streaming decode turns

Run `decode-stages.sh HOST IMPORT_DIR samples.json first.json` with the
same import and timing panel as the paired client. It runs one request
at a time with tracing enabled and validates all final IDs and log
probabilities against the independent service run. The first six prompts
warm up the service.

For separately recorded service runs, append `first` or `repeat` after the
JSON path, for example `decode-stages.sh HOST IMPORT_DIR samples.json local4.json first`.
The diagnostic checks the panel digest, tokenizer and stable IDs across both
rounds, then compares the selected round with a new instrumented replay.
This mode does not produce a paired latency verdict.

For the last 15 tokens, stream sums CUDA intervals, forward sums worker
forward durations, turn sums actor execution times, and span runs from
prefill completion to final decode completion on the scheduler clock.
These overlap. Service is the uninstrumented client interval from the
supplied timing file. Tracing adds overhead. Use the paired report alone
for the latency verdict.

### Unlabelled graph replay

Run `bash replays/benchmarks/decoder_panel/trace.sh "$host" "$checkpoint" "$panel" > candidate.json`
with the timing prompt panel. Each record contains the ordered case number,
input length and 16 greedy IDs with their log probabilities. The report binds
the exact panel bytes. Compare probabilities only while both generated prefixes
and the current token match. This offline replay has no service timing data.

### Check single-rank reference weights

For trusted BF16 graph and reference artifacts, run from this directory

    go run weights/main.go "$checkpoint/model.safetensors" "$reference/core/weights"
    go test weights/*.go

The checker uses the observed unquantized single-rank layout. It groups graph
tensors by layer, sorts their names within each group and compares the full
payload in order with each reference shard. It rejects gaps, overlapping
offsets, extra shards and mismatched bytes. The reported SHA-256 values bind
the files for later comparison. This does not validate the compiled execution
graph, runtime precision or publisher identity.

### Reproduce the paired graph gate

Run the following command with an installed native host, two exported graph
directories, a new output directory and an independently launched loopback
peer using the verified single-rank weights and sampling policy.

    ./run-paired.sh "$HOST" "$PT2" "$ONNX" "$REFERENCE_WEIGHTS" "$PORT" \
        "$POINTS" "$QUESTIONS" "$SOURCE_ANSWERS" "$OUT"

This requires Bash, Go, jq and GNU coreutils. The runner verifies identical
checkpoints and reference payloads before timing. It imports both checkpoints
in an isolated cache with one session and a 1024-token context. It checks
worker equality and records host, worker, package,
client and checkpoint fingerprints before and after measurement. Each graph
gets a device pass and two timed passes around a forward/reverse quality pass.
Only a successful joint timing and quality verdict returns zero. A failed
verdict still writes report.json. Treat a missing or incomplete report as a
failed run. Retain the original export records and separately check which
files and precision settings the peer actually loaded. Lifecycle and allocation
probes run separately so they do not perturb the timings.

### Prefill on the question panel

Run `prefill-lengths.sh BASE_HOST CANDIDATE_HOST CHECKPOINT QUESTIONS` with
the frozen 384-question panel. Each host imports the checkpoint and the
baseline host executes both deployments, in A B B A order. The first two
prompts warm each process before the full pass. The report sums the
device intervals of every prefill chunk and groups requests by whether
their full length is divisible by 16. The script rejects changed first
IDs. It measures local scheduling changes separately from the independent
peer latency and accuracy checks.

## Replaying identical histories

Run `replay-prefixes.sh HOST CHECKPOINT PROMPTS PAIRED_TIMING CANDIDATE_TRACE`
with a greedy capture from the loopback client and the matching output of
`trace.sh`. Each request contains the original prompt and zero to fifteen
previous peer tokens. There is no session reuse across histories. The script
checks the final cached length and verifies each first prediction and score
against the candidate trace. Each pair in `predictions` contains the selected
ID and its log probability in prompt-major order.

`matches` includes all recomputed positions, even after the natural streams
have diverged. `shared_decode` excludes the first prediction and compares
incremental and recomputed choices against the peer only while their input
histories agree. The first different choice still has a shared input. This
diagnostic neither scores labelled answers nor measures service latency.

## Test installed decoder archives

Use trusted local archives and their adjacent checksum files. CI also runs
the first step independently with no GPU.

```sh
.github/scripts/smoke-decoder.sh VERSION DIST NEW_INSTALL_DIR
bash replays/benchmarks/decoder_panel/check-bundle.sh VERSION DIST PT2 ONNX WEIGHTS PORT PROMPTS QUESTIONS SOURCE SECOND_MODEL NEW_REPORT_DIR ARCHIVE_QUALITY...
```

The short invocation measures graph imports only. For standard checkpoint
qualification use the following options before VERSION, in this order.

```sh
--fresh-peer LAUNCHER --checkpoint ORIGINAL_DIR --topology FIXTURE VERIFIER \
    --holdout HOLDOUT_JSON HOLDOUT_SOURCE
```

[Rebuild both question sets](questions/) and use AxonMill source_panel with
`--disjoint-from questions.json` on the holdout. Use the model manifest
in the order recorded by the timing fixture. Run
`bash test-holdout.sh questions.json holdout.json HOLDOUT_SOURCE` here
to test the input checks. The full run checks the frozen topology once
and compares direct loading and both imports on each panel. It starts
four independent reference processes. Both panels must pass the latency,
answer retention, score stability and memory checks. Development history
applies only to the original questions. The verdict records within-process
score drift separately from changes between the two reference processes.

To give each graph a fresh reference process, put `--fresh-peer LAUNCHER`
before `--checkpoint` or before the host argument to `run-paired.sh`. Use
a trusted local executable that launches the reference with `exec` on
127.0.0.1 at the requested port. Leave the port free and omit PEER_PID.
The launcher must supply the capacity flags checked in `capacity.jq`.
Disable persistent scheduler cost caching for a cold-start comparison.
The runner checks the socket owner, executable digest, argument digest and
capacity settings before and after each capture. It stops its own child
after sampling memory. No prompt, score or trial is discarded. Report this
configuration separately from runs that reuse a single reference process.

Optionally prepend `--base-only` to either script to cap each single-session
paired import at its mandatory memory budget. The same cap applies to the
device timer. The remaining functional checks still exercise the normal
planner, including optional layouts and shared deployments. Without either
flag the original shared-peer procedure and deployment defaults apply.

For a separate multi-session check, run `bash base-budget.sh HOST IMPORT_DIR`
on a fresh single-model CUDA import. The script updates its deployment file.
It reserves the weights and workspace once and the per-session state for
every imported slot. The host must resolve the capped deployment without
optional layer views.

The full standard check also requires workers with native continuation
support. It reruns the five scored prompts on each graph import and the
direct checkpoint after the timed comparison. The three reports must
match on worker bytes, every partial output, KV position and final score.
The shared-service probe uses `--resume` with the Torch Export import and
the second model. Earlier runtime archives without native continuation
support can still be checked out with their original benchmark scripts.

Build the SM120 prefill trial on a local GPU with the CUDA toolkit and cuBLAS.
The build runs the tile tests and checks the worker symbols before packing
`muxrt-decoder-trial-VERSION-linux-x86_64.tar.gz`. It leaves the release
runtime archive untouched. Use the same builder for both archives.

```sh
.github/scripts/package-release.sh VERSION --decoder-trial
.github/scripts/package-graph-builder.sh VERSION --decoder-only
.github/scripts/smoke-decoder.sh --trial VERSION dist NEW_INSTALL_DIR
```

To select that archive for the full panel, insert
`--trial-checkpoint ORIGINAL_DIR --topology FIXTURE VERIFIER` before VERSION
in check-bundle.sh. Supply the original sharded checkpoint, the frozen
decoder fixture and the SDK verification executable described below.
The topology check runs on the same installation before service timing.
For a standard runtime, `--topology FIXTURE VERIFIER` also works on its own.
The runtime must carry TRIAL.txt. After timing and lifecycle tests, the
installed host imports the checkpoint with one session. It must load the same worker
bytes as both graph paths and match their outputs in both orders. The same
deployment runs 175 split-window requests and 1152 question replays.
A second import with identical worker bytes runs 16 interleaved
requests in two slots. An error stops the run before verdict.json.

The second command repeats installation in a private directory, checks the
runtime before adding the builder, and runs the paired checks above. Supply
a second native model directory for the 300-cycle lifecycle test. Append
all previously verified greedy quality.json captures for the same model,
panel, precision and device. At least one is required. The archive check
adds every previously correct peer answer to both live comparisons. It
ignores old local predictions when judging the current build. Each graph
has a separate history report even if live scores disagree. Live score
equality and the strict same-build restart checks remain independent.
If only peer log probabilities differ, run-paired.sh records every affected
question in peer_score_drift and fails quality. This lets check-bundle.sh
finish independent lifecycle checks while keeping passed=false. The standalone
paired-graphs.sh rejects the discrepancy before reporting unless invoked
with --report-peer-drift. Local drift and changes in peer choices still abort.
The replay check uses the first 16 prompts with at least 128 IDs and requires distinct
117-token prefixes to exercise new inputs on the same graph. Keep the
independent greedy peer listening on 127.0.0.1 throughout the run. Linux
ss, readable /proc process information and nvidia-smi are required. Check
peer precision, cache settings and loaded model separately. The executable
hash and weight audit alone cannot prove the peer's live configuration.

After timing, two extra passes sample GPU memory every 10 ms. Both token
streams must reproduce their first run. The reported high water marks
cover the peer PID and the isolated cached worker. Each worker sample
maximum must be no higher than the matching peer
maximum. The installed package also runs check-capacity.sh against one
import with two different session limits. The bundle also verifies that the peer command line explicitly
sets concurrency to one, KV capacity to 1024 with extension disabled,
zero draft tokens, and zero prefix cache memory and disk. Short peaks may be
missed. The lifecycle test measures two workers separately.

A complete verdict.json with exit 1 records a failed timing, sampled memory or quality
check. An incomplete run is never sufficient for acceptance. A zero exit
only covers these checks on the supplied archives, including when testing
experimental binaries. It does not authorize publication.

### Compare independent quality captures across restarts

Run `repeat-quality.sh QUESTIONS SOURCE CURRENT_QUALITY PRIOR_QUALITY ...`
on paired quality files from the same model, precision, worker and peer
configuration. Check binary identity and actual launch settings separately.
The script checks the labelled panel, tokenizer and question order, then
compares the current local choices against every correct source or peer
choice in the supplied runs. When reverse responses are present, every row must include them. Either
direction can establish a required peer answer. Both local directions
must retain it. Older forward-only files still contribute their answers.
A missing required answer or unstable choice
on either side produces a JSON report and exit 1. Score changes alone are
diagnostic. A single invocation of paired-graphs.sh still checks both
exports within that session. The restart check cannot certify speed or
prove that input files came from separate processes.

Run `profile-quality.sh QUESTIONS SOURCE CURRENT_QUALITY ARCHIVE ...` to
separate required answers into those the peer got right on every capture,
on some captures, or on none (source only). The first local run is scored.
Peer miss sets are grouped against the same union. Repeated files count
as captures, so counts do not estimate probabilities. This command keeps
the archive exit status even when all losses are intermittent.

### Frozen decoder topology

Freeze the decoder archives, compiler revision and operator registry
before creating the independent fixture. Build the Rust SDK example from
the same checkout as the runtime. The check pairs it with the archive's
CUDA probe in a temporary directory and leaves the installation intact.

```sh
cargo build --locked --release -p muxrt --no-default-features --features scheduler,decoder-chat --example verify_generation
bash replays/benchmarks/decoder_panel/verify-topology.sh \
    --verifier "${CARGO_TARGET_DIR:-target}/release/examples/verify_generation" \
    --expected-inputs replays/evidence/graph-checkpoint/frozen-decoder/inputs.sha256 \
    "$INSTALL/bin/muxrt" FIXTURE NEW_REPORT_DIR
```

Use the fixture from AxonMill tests/check_frozen_decoder.py. Each frontend
must provide a separate compiled directory with matching artifact bytes.
The client runs the direct SDK first, then submits the same prompts in
reverse order to a private shared service. It checks eight greedy IDs and
their log probabilities per request. Both graph imports also replay each
prompt at prefill limits 512, 127, 17, 15, 7 and 1. The trace must show
progress within each limit, and the complete reply must match the SDK.
The full-prefix replay separately
feeds the original prompt and preceding source IDs at every position.
The comparison report distinguishes full-prefix differences from changes
on the incremental path while generated histories still match. Any ID
mismatch fails this test. Check the report and exit status together.

## Local cost of a prefill cap

Run the same deployment twice on loopback. The second process receives a
positive prefill cap. Keep the same timing prompts, tokenizer and warmup
order as the independent service test.

```sh
go build -o "$WORK/pair" loopback.go
for cap in 256 127; do
    "$WORK/pair" "$HOST" "$DEPLOY" "$MODEL" self "$PROMPTS" timing "$TOKENIZER" "$cap" > "$WORK/$cap.json"
done
jq -es -f windows.jq "$WORK/256.json" "$WORK/127.json"
```

The extra argument is accepted only for self timing. These reports use
mode `windows`, so release comparisons reject them. The summarizer
requires identical IDs and log probabilities on all prompts including
warmups and checks agreement across runs. Times are in milliseconds.

## Check the direct checkpoint against the exported graphs

After check-bundle.sh, use the host unpacked from the same runtime archive
and the original sharded model (not either exported artifact).

```sh
bash check-direct.sh "$HOST" "$CHECKPOINT" "$PROMPTS" "$QUESTIONS" "$REPORT/paired"
```

This requires a timing panel with local_source_sha256. It checks those file
digests, imports the standard model with a 1024-token context, then runs the
timing prompts and questions in both orders. Only the runtime bin directory
is on PATH during import and generation. Both sequences must reproduce the
IDs and log probabilities from both measured local graph paths. The result
records the host, worker and response digests. This check measures parity
and does not qualify a model for release.

### Window stability through decode

```sh
bash check-panel-windows.sh "$HOST" "$DEPLOYMENT" "$QUESTIONS" 3 capture.jsonl.gz
```

The default count of one checks only the prompt result. Three checks
that result and two decode steps. Use a deployment with context 1024,
one session and the matching tokenizer. The optional final path saves
the ordered responses and scheduling traces without overwriting a file.
Each question runs at prefill limits of 512, 256 and 127 tokens. The
largest limit can still split a long prompt. The verifier checks real
prefill progress, decode positions and every token and log probability.
This test expects fixed-length output on the frozen panel.

### Untimed top-score diagnostics

The standard single-score `peer_tie` field only detects a returned winner
missing from the one-entry top list at the same maximum. It cannot count
all ties. To inspect score gaps, run separate forward and reverse requests
on the dedicated greedy service. The output contains 16 token IDs and log
probabilities per request. This diagnostic never supplies service timings.

```sh
bash replays/benchmarks/decoder_panel/peer-ranks.sh QUESTIONS PORT >peer.jsonl
NVCC_PREPEND_FLAGS=-DMUXRT_CAPTURE_RANKS bash extensions/hybrid-cuda/build.sh NEW_PLUGINS --trial-prefill
```

Use these plugins in a disposable copy of the runtime. Set MUXRT_RANKED
to a new absolute file path for the diagnostic worker. Run
`quality.sh --scores HOST CHECKPOINT QUESTIONS` with that environment and
compare its output with the uninstrumented run. Greedy readback must agree
with the first ID in the independently sorted logits. The rank file has
one array of 16 [ID, raw logit] pairs per request, in the same order as
the peer JSON Lines. Keep results separate from normal archives. AxonMill
rank_alignment compares both captures with the paired and historical runs.

Set `MUXRT_RANK_REFERENCE` to a second fresh path to recompute the same
16 rows from the original embedding file. The worker reads the final
BF16 hidden vector after greedy selection and accumulates each dot product
in FP64 on the CPU. Each line preserves the GPU rank order. The raw host
scores help separate rounding at the classifier from earlier changes in
hidden state. They cover only the selected rows and do not affect sampling.
The diagnostic also works with the default build without `--trial-prefill`.

### Check score changes when request order reverses

Use an installed decoder with a trusted deployment and a launcher that
executes a new loopback reference process. Reserve the GPU for this test.

```sh
bash order-study.sh HOST DEPLOY_DIR TOKENIZER PORT LAUNCHER PROMPTS QUESTIONS NEW_DIR
bash order-report.sh PROMPTS QUESTIONS NEW_DIR
```

The four processes run in standard, extra warmup, extra warmup, standard
order. All run the original 30 timing requests first. Extra warmup sends
both engines four cycles of 513, 768 and 1023 synthetic input tokens
before scoring. Each request generates one token. The probe keeps the
original panel order, then reverses it and swaps the first endpoint.
It saves both sets of scores even if answers differ. The report lists
question IDs with any change across the indicated passes. A successful
report means the captures are readable and comparable. The diagnostic
modes are excluded from the release quality verifier.

### Screen a trusted worker before timing

Run once per original checkpoint with the same candidate executable.
Use a manifest from the trusted checkpoint preparation step, in
sha256sum format with the config, tokenizer and every SafeTensors
shard. Include the index file when present. The manifest digest must
match the one supplied to AxonMill for this checkpoint.

```sh
bash capture-worker.sh HOST WORKER CHECKPOINT MANIFEST QUESTIONS NEW_CAPTURE
```

The driver uses a private cache and deployment, context 1024 and one
session. It sends only token IDs and greedy generation parameters to
the model, first in panel order and then in reverse. The native stream
returns replies in submission order. The capture records both values
even when they disagree. Supply the resulting JSON as a worker run to
AxonMill's cross-checkpoint evaluator alongside native and peer controls.
A valid capture alone makes no claim about retention or speed.

For a single NVIDIA GPU, add `--cuda` before HOST to bind the capture
to the host binary, GPU model, compute capability, driver, memory size
and deployment limits. The driver checks the same GPU UUID before and
after execution and pins CUDA to that UUID. The report omits the UUID.
This mode expects one GPU in nvidia-smi and CUDA_VISIBLE_DEVICES either
unset or set to its full UUID. The original command remains available
for portable captures without target metadata.

### Verify the installed pair before timing

```sh
bash capture-graphs.sh HOST PAIRED_DIRECTORY BUILD_REPORT QUESTIONS NEW_OUTPUT
```

Use the two directories and JSON report from the same AxonMill
`hybrid-bundle --paired` build. This command reads the expected file
hashes from the report and independently checks both imports. It uses
`capture-worker.sh --cuda HOST --installed` so the imported worker is
left in place. Only matching target metadata, worker digests, panel IDs,
token choices and log probabilities in both orders produce a pair file.
Pass that file to AxonMill with `--graph-pair WORKER KEY NEW_OUTPUT`
alongside the direct CUDA capture for the same model. Build reports
and model files must come from a trusted source.

### Compare graph imports when the engines cannot share device memory

For a process-level diagnostic, build the paired checkpoints with an
explicit prefill policy and save AxonMill's build JSON. Use a local
Hyperflare 0.7.8 launcher that executes the audited core on loopback port
18789 with --verify-weights and --no-scheduler-cost-cache. The core must
use a matching BF16 recipe, tokenizer, greedy sampling and no prefix reuse.
Check these settings independently. The weight audit compares raw tensor
bytes and cannot establish activation or KV precision.

```sh
bash run-graph-sequential.sh --fresh-peer "$CORE" "$LAUNCHER" \
    "$HOST" "$PAIR" "$BUILD_JSON" "$QUESTIONS" "$NEW_DIR"
bash check-alternating.sh "$NEW_DIR"
```

Each process completes two timing rounds around the 384 questions in
both directions. The order is PT2, reference, ONNX, reference. Only one
engine is resident at a time. The comparison checks all 24 medians,
retention in both directions and repeatability within and across processes.
Exit 1 with a completed report indicates a measured miss. The offline
checker returns 2 for invalid evidence. Use test-alternating.sh for CPU
regression tests. This diagnostic cannot certify per-request alternation,
historical retention, device times or peak memory.

### Repeat checks

Pipe native one-token raw logits to `check-repeat REQUESTS.jsonl VOCAB_SIZE`.
Each input expects one finite FP32 row in request order. The checker retains
the first row per distinct input and reports bit differences across all scores.
Exit 0 means identical repeats, 1 indicates drift and 2 indicates invalid
data or no repeats. Run `bash check-repeat.sh` for fixture tests.
