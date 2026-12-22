# MuxRT graph runtime for Linux x86_64

Choose decoder-runtime for native text generation, graph-runtime for
the smaller token ID interface or the full MuxRT archive for plugins. Extract into a fresh
directory. Both provide the same bin paths. Keep bin/muxrt-cuda-probe next
to bin/muxrt on the NVIDIA CUDA host.

For offline import, extract one matching builder into the same parent
directory. Use muxrt-decoder-builder for autoregressive exports or
muxrt-graph-builder for the complete set of checkpoint providers.
Both builders can select measured graph plans and batch widths.
Only the full graph builder ships the denoiser package inspector and accepts
`denoiser-plan-v1` and `denoiser-batch-v1` policies. The full builder registers
these policies in `graph/policies.py`. The decoder build installs an empty
table, so leftover provider modules cannot activate these policies.
The decoder runtime accepts exported graphs through `import --graph`.
Use AxonMill's `decoder-v1 --checkpoint` to start from local weights.
The provider-based `import CHECKPOINT OUT --graph SOURCE` command
requires graph-runtime or the full product with the corresponding providers.
Use a fresh directory when switching builders. Activate a trusted Python environment with
ONNX for .onnx or PyTorch for torch.export .pt2 files. Run from the
installation root, using a new destination for each trusted input.

```sh
bin/muxrt import --graph model.onnx onnx-deployment
bin/muxrt import --graph model.pt2 torch-deployment
```

## Reuse existing decoder graphs

With a matching AxonMill optimizer, pass a text asset directory and
one trusted exported graph or a pair. Put the source option immediately after the
new output path. Either import order works. Keep external ONNX tensor
files at their original relative paths.

```sh
# Choose one input mode. A single .pt2 works here as well.
bin/muxrt-build-decoder "$OPTIMIZER" "$ASSETS" decoder --from-graph decoder.onnx
# Alternatively, check the two frontends against each other.
bin/muxrt-build-decoder "$OPTIMIZER" "$ASSETS" paired-decoder \
  --from-graphs decoder.onnx decoder.pt2
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

Use the exporting model's tokenizer.json and config.json including
vocabulary size and EOS IDs, plus generation_config.json for EOS overrides.
The graphs supply capacity. A single input is rechecked after planning and
gets a decoder-source-only-v1 receipt. It cannot establish cross-frontend
agreement. For paired input both imports must agree on graph and weight
identity. The builder creates a new plan and runs the native text smoke
checks. This route skips checkpoint capture and the safetensors audit.
Use the checkpoint build for independent parameter verification.
Offline imports still require a Python build environment.

## Build a runnable decoder directory

On the CUDA build host, verify the checksums of the matching decoder-runtime
and decoder-builder archives and extract both into the same parent directory.
Activate the Python export environment described below. Use a trusted
standalone AxonMill executable, a supported local checkpoint with tokenizer.json
and EOS IDs, and a new output directory in an existing parent. The installed
helper requires Linux coreutils and jq.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" decoder
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

Checkpoint builds default to eager capture. To preserve PyTorch SDPA semantics
with a compatible AxonMill, place `--attention sdpa` before the tuning options.
This option does not apply to supplied graphs. Fresh `graph_suite` builds accept
the same flag. Replaying saved trials uses their recorded capture mode.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" sdpa-preview \
    --attention sdpa --auto-tune 128 --save-trials sdpa-trials
```

The builder checks the runtime version, imports both formats, audits the
weights and runs cold and warm generation before publishing the BF16 preview
with capacity 640. Only the output directory is needed on the target GPU host.
From a MuxRT checkout, you can instead use
`.github/scripts/build-decoder-bundle.sh "$VERSION" dist "$OPTIMIZER" "$CHECKPOINT" decoder`
to verify and unpack both archives from dist/ in a temporary directory.

For concurrent requests, use a matching builder and AxonMill to compare
batch widths under one fixed session limit. The arguments below allow four
sessions, reserve at most 4096 MiB for all sessions combined and compare
widths 2 and 4 with a serial baseline. Supply a checkpoint or both graphs
via `--from-graphs`. This mode runs separately from `--auto-tune`.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" concurrent --measure-widths 4 4096 2 4
concurrent/bin/muxrt run concurrent/deploy.json < requests.jsonl
```

Use the original GPU for this measured deployment. Inspect `width-report.json`
for the requests and timings and `width-policy.json` for the chosen width.
Both imports must agree on the selected package. The builder keeps one
copy of the weights and records the measured scheduler in `deploy.json`.
A conflicting scheduler setting prevents service startup. The comparison
covers the built-in short request bursts only.

The fast build uses 512 prefill rows and 16 stream turns. With an
optimizer advertising `--fast-decode`, the helper asks AxonMill for a
fixed combined replay plan with compact scratch storage. See
`decoder/plan-choice.json` for the actual choice. Unsupported graphs
keep the seed. Older optimizers use the original fixed build. This path
does not time candidates. See the [preview comparison](../replays/evidence/graph-checkpoint/fast-build/)
in the source checkout.

For a smaller physical CUDA pool on a single-session decoder, run

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" compact --reserve-session
```

This optional fast build requires an importer, worker and optimizer supporting
`reserved_session`. AxonMill requests graph replay with one contiguous arena.
MuxRT allocates the weights and arena before readiness and seals the pool.
Each request leases the arena exclusively and constructs fresh logical state.
No KV entries are shared across requests. The scheduler retains the original
admission budget. Physical backing can shrink without promising extra slots.
Unsupported graphs fail explicitly. With `--auto-tune` the option instead
compares dynamic and reserved execution for each supported replay plan.
Recent optimizers measure the seed and combined plan separately on workers
supporting unpaired replay. The original direct plan stays eligible.
When building a two-slot group, the builder validates each single-session
reservation, removes it along with its capture binding in the new package
and rechecks the per-session workspace. Group admission uses two dynamic
slots. Benchmark the group separately. To include a shared prefill layout on CUDA 13,
supply a supported provider and the minimum prompt rows to use it.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" tuned \
  --auto-tune 128 --reserve-session --linear-provider cublas-prefill-shared \
  --linear-min-rows 128 --protect-from decoder/sources.json
```

The first 128 limits session memory in MiB. The second is a row threshold.
The protected receipt in this example comes from the default fast build
of the same checkpoint. Use an optimizer and builder supporting measured
reserved sessions. Selection still checks peak memory, outputs and latency
on both imports. Use a separate run for CUPTI profiling.

To check a representative workload during tuning, add
`--check-texts ./texts.json` to the auto-tune command above. Supply a
JSON array of distinct unlabeled strings, separate from release questions.
AxonMill encodes them with the local tokenizer and rejects plans that
change any first prediction relative to the original on either import.
The text checks run outside timed requests. The runtime receipt includes
the ordered panel digest under `tuning.check_cases_sha256`. This checks
preservation of predictions. External accuracy still requires labeled
questions and both peers.

For a reproducible local comparison, add `--save-trials ./tuned-reports`
to a measured build with a matching AxonMill. Choose a new directory
outside the deployment. It holds the candidate plans, rejected proposals,
both measurement runs, selection policy and source receipt. These are
offline build results. They may remain if the final runtime smoke test
fails. Only deploy the runtime after the builder exits successfully.

To limit additional prefill weight storage, pass the
[bounded strategy](../replays/evidence/graph-checkpoint/bounded-prefill/strategy.json)
to an AxonMill optimizer supporting `prefill_weight_mib` (221b6dc or compatible).

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" candidate \
  --auto-tune 128 --strategy-file ./strategy.json --event-trials \
  --decode-first --protect-from decoder/sources.json
```

The example allows 80 MiB for additional BF16 layouts. This is independent
of the 128 MiB session limit. AxonMill chooses per-weight storage offline.
MuxRT accounts for each private copy and one reusable buffer sized for
the largest shared matrix. The runtime receives the ordinary plan without
any strategy file. Whole-process peak includes other allocations. Check
both the measured peak and the scheduler's resident memory reservation
before choosing a deployment.

To measure plans on the target GPU during the same build, set a
per-session workspace budget in MiB. For example, run

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" tuned --auto-tune 128 --decode-first
jq .tuning tuned/sources.json
tuned/bin/muxrt generate tuned "The capital of France is" 12
```

To compare additional offline methods in the same build, pass a trusted
AxonMill strategy file. The builder resolves the file before switching to
its private working directory. Only the optimizer interprets its contents.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" candidate \
  --auto-tune 128 --strategy-file ./strategies.json --protect-from decoder/sources.json
```

Use an optimizer supporting `decoder-strategies-v1`. Programs referenced by
the file run with your permissions on the build host. Keep them separate
from model inputs. The deployed runtime needs neither the programs nor
the strategy file.

Append `--event-trials` to try extra single-row schedules from the worker's
GPU timings without building a collector. This requires a worker that
reports dispatch keys and a matching optimizer. The same option is
available for fresh builds in the multi-checkpoint suite. Both imports
still have to pass the ordinary output and end-to-end measurement checks.

With replay-aware AxonMill, use the following to compare hardware timing
proposals against the default decoder and its reserved-session variant.
The worker collects events outside CUDA Graph capture. The optimizer then
times complete deployments with replay enabled, including the unchanged
baseline. The installed runtime only needs the selected plan.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" measured \
  --auto-tune 128 --reserve-session --event-trials --decode-first \
  --protect-from decoder/sources.json
```

Alternatively, append `--calibrate-with "$COLLECTOR"` to include native dispatch
calibration with a trusted CUPTI collector. With a current AxonMill build, `--decode-first` prioritizes continuation
among eligible plans. Omit the flag to balance first-token and continuation
latency. The holdout speedups compare against the initial MuxRT plan only. Use the latest
decoder-only optimizer to retain a compact tuning receipt in sources.json.
The collector and temporary trials are excluded from the bundle.

For a rebuild of the same checkpoint, pass a trusted previous fast or tuned
preview receipt. You can also use the decoder policy from a paired competition.

```sh
bin/muxrt-build-decoder "$OPTIMIZER" "$CHECKPOINT" upgraded \
  --auto-tune 128 --protect-from decoder/sources.json
jq .tuning upgraded/sources.json
```

Current builders and optimizers record `physical_plan_sha256` in
`sources.json`. Older tuned previews can use `tuning.graph_sha256`.
An older fixed preview with only a source graph digest cannot serve as
a reference. Use the same candidate settings,
including calibration when needed. AxonMill remeasures the old plan
on the current host and checks both phases and memory before replacing
it. If the plan is absent, fails the baseline checks or belongs to
different weights, the helper leaves the output unpublished. This
comparison covers plans on the new worker only. It does not compare
two runtime versions.

AxonMill checks the Torch export against the ONNX import and delivers one deployment.
The helper removes the unpacked build tree, checks the relocated package
and compares two native completions before publishing the output directory.
This preview has no external performance or accuracy qualification.
Use the [paired workflow](#build-a-paired-bf16-decoder-from-a-local-checkpoint)
to run both formats independently.

### Build manually from an installed host

Extract decoder-runtime and decoder-builder together on the build host.
Use AxonMill b3b50af or a compatible standalone optimizer and the build
dependencies listed below. Start with a trusted local checkpoint that
includes tokenizer.json and EOS IDs.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$PWD/bin/muxrt" --checkpoint "$CHECKPOINT" \
  --capacity 128 --stream-turns 16 --bundle-runtime --audit-weights --output decoder
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

Copy the complete decoder directory to a compatible Linux NVIDIA machine.
The executable, probe, worker, model, tokenizer and runtime notices travel
together. Python, the graph builder and the optimizer stay on the build
machine. Use a compatible driver and install any optional backend libraries
required by the selected plan. Review checkpoint licensing before redistribution.

This checks both source formats and runs a short native generation before
delivery. Use the paired workflow below to qualify both deployments.

### Tune a bundle on the deployment GPU

With AxonMill e882219 or compatible, use the matching builder with ranked
score measurement. Choose a single-session workspace budget in MiB, allowing
extra memory for weights and CUDA overhead.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$PWD/bin/muxrt" --checkpoint "$CHECKPOINT" \
  --capacity 640 --auto-tune --max-session-mib 128 --audit-weights \
  --bundle-runtime --output tuned
tuned/bin/muxrt generate tuned "The capital of France is" 12
```

AxonMill measures plans through MuxRT on both imports, then packages the
selected deployment. Inspect `tuned/competition/policy.json` for the decision.
Automatic tuning uses 16 output tokens in total, including the first token.
The installed builder accepts `--measure --decoder --generated 16` and
reports `first_ns` and `next15_ns`. Without `--generated`, the standalone
measurement command keeps the legacy 17-token workload.
Use `--measure-plans screen.json holdout.json` alongside `--auto-tune` to
replace synthetic timing prompts with your own workload. Complete the
external quality and speed checks before promoting a bundle.

### Projection planning and storage

AxonMill chooses a graph plan offline. During inspection and loading,
MuxRT uses the same host-side [ProjectionPlan](../extensions/graph-cuda/projection_plan.hpp)
to validate providers, layouts, staging bounds and shared or copied
prefill storage. The plan contains no CUDA handles. Phase changes are
bound by physical node position during lowering.

[ProjectionStorage](../extensions/graph-cuda/projection_storage.cuh)
binds device allocations to instructions. Loading reserves buffers before
binding, then checks the execution plan, state layout and scratch slots
before copying or packing matrices. Inspection skips device allocation
and packing. A routed alternative borrows the base allocation only after
checking the panel layout. The deployment format is unchanged.

### Reuse a single decode executable

A supported native worker advertises `decode_graph` in the base mapping.
An offline plan can request `decode_graph: true` for a greedy single-session
decoder with contiguous history, blocked prefill and paired projections.
The builder and worker reject incompatible plans, including custom
operators, delegated decode, sliding histories and batch widths above one.
A worker advertising `graph_prefill` also accepts cuBLAS for prefill with
packed native decode. It can keep separate prefill weights or use the shared
prefill workspace. Both paths retain the same dependency checks for native
decode. The plan contains no CUDA handles or device pointers.

In a grouped direct stream the command fence owns one CUDA Graph executable.
Every decode step captures its current addresses, shapes and scalar arguments.
The worker updates the executable before each launch and reinstantiates it if
CUDA rejects the update. Only native branches with nonconflicting input
and output ranges can overlap. Cancellation discards unfinished capture.
Prompt processing, ordinary single turns, diagnostic tracing and calibration
use direct submission. Omitting the field preserves direct execution.

## Qualify multiple checkpoints on one GPU

From the MuxRT checkout with matching installed runtime and builder, use
AxonMill 0fdd6a5 or compatible. The original checkpoint supplies the
tokenizer for the [frozen question panel](../replays/evidence/agent-mix/channel/README.md#quality).
The other checkpoint receives the same questions as plain completions.
Use an idle GPU and Python executables for each reference environment.

```sh
python3 -Bm replays.benchmarks.graph_suite \
  --host "$HOST" --optimizer "$OPTIMIZER" --max-session-mib 128 \
  --original "$ORIGINAL" --panel "$PANEL" \
  --workload first "$ORIGINAL" --workload second "$OTHER" \
  --vllm "$VLLM" --sglang "$SGLANG" --output "$REPORTS"
```

To qualify measured previews, replace `--max-session-mib 128` above with
`--trials "$SAVED" --verifier "$VERIFIER"`. Keep `--optimizer` pointed
at the original planner executable. SAVED contains one directory per
workload, each created by `muxrt-build-decoder --save-trials`. Use a
verifier that supports `restore-decoder-v1`. Each preview must have
been built at capacity 640. The suite restores the measured plan from
the saved reports and local checkpoint, checks each imported artifact,
then runs fresh comparisons with both external engines. No new strategy
or protection flags apply to restored plans. Temporary exports and
packages are released after each workload. With `--bundle-output` only
the selected deployment survives staging until all workloads pass.

Use the same `--strategy-file "$AXONMILL/docs/session-trials.json"` for this
command and for the installed decoder builder with a matching optimizer.
This example compares dynamic and reserved session storage with native
and shared prefill. AxonMill owns the trial definitions. MuxRT passes the
file only to the offline build for each checkpoint. To protect an existing
deployment add `--protect-from "$PREVIOUS"` with one prior report or
preview directory per workload. A selected plan must still pass both
external engines before `--bundle-output` publishes any workload.

With AxonMill 88fd41e or compatible, add trusted offline strategies to
the command above using repeatable `--propose-with PROGRAM`,
`--search-with PROGRAM` or `--pipeline-with NAME PROGRAM [PROGRAM ...]`.
The runner asks AxonMill to include the built-in candidates in the same
competition on every checkpoint. Only the offline optimizer invokes the
programs. Selection replay and external release checks stay unchanged.
Use new builds for this comparison. The runner rejects strategy options
with `--pairs` because those plans are already selected.

For a fresh build, `--calibrate-with "$COLLECTOR"` passes a trusted
CUPTI collector to AxonMill for a separate measurement of each native
decoder. The collector and timing cache stay outside the deployed runtime.
Add `--decode-first` to rank eligible plans by their minimum continuation
speedup. The default balances both phases. Both modes enforce the same
first-token, decode, output, reservation and peak memory checks. On
prebuilt pairs the runner reads the ranking from each recorded policy
and verifies the choice from both measurement reports. Neither option
changes the external release gates.

To protect a previous plan on a fresh build, pass
`--protect-from "$PREVIOUS_SUITE"` with the same workload names. The
runner reads the physical plan and weight digests from `NAME/build.json`
or a preview at `NAME/sources.json`. Supply only one per workload.
AxonMill remeasures the plan alongside the alternatives. The runner
checks the new pair against the previous weight digest before starting
external comparisons. Matching the plan does not transfer a prior
qualification to a different worker or host.
Keep the same strategy providers available. If the plan is absent or
fails the current seed checks, the build stops. Both phases, reservation
and peak memory must also match or improve on the protected graph.
The optimizer records the digest for independent replay. Use `--pairs`
only to replay existing choices with their recorded protection.

Calibration records identify the worker by its exact bytes. The release
workflow compares workers extracted from the full and decoder-only builder
archives. A fixed CUDA compiler seed and removal of temporary source names
keep identical builds from invalidating measurements. Recalibrate if the
worker digest changes.

The runner auto-tunes each checkpoint, checks both graph imports, collects
vLLM and SGLang comparisons and removes its temporary exports and weights
before building the next pair. For existing measured pairs replace
`--max-session-mib 128` with `--pairs "$ROOT"`. Each subdirectory named
after a workload must include the exports and the weight audit. Use the
original optimizer for those pairs and `--verifier` for a newer checker.
Use `--sglang-path` if SGLang needs a separate Python module directory.

A complete comparison writes `suite.json` and returns 0 for parity or 1
for a failed gate. A failed gate on one checkpoint still allows the other
comparisons to run. Invalid evidence or a failed capture stops the suite.
The runner leaves completed reports in the requested new output directory.
By default it only generates reports. To independently replay the decisions use
`check-decoder-suite-v1 --require-selection` with one `--workload` triple
(name, original labels file, report directory) per checkpoint.

### Deliver a full suite in the same run

With AxonMill 2a9bdc9 or a compatible verifier, append
`--bundle-output "$RELEASE"` to the suite command. Choose a new directory
outside the reports tree. The runner includes text assets when building
temporary pairs. When using `--pairs`, build the pairs with `--text` first.

The runner keeps one measured deployment per passing checkpoint in private
staging while the remaining checkpoints run. It deletes temporary exports
and the peer deployment after each comparison. Allow space for the retained
weights and the final copies. The verifier replays the internal choices,
checks the entire external suite and runs a native generation test per
bundle. Only a successful suite produces the release directory. A failed
comparison leaves reports and no bundles. Prebuilt pairs remain untouched.
For the example above, run `"$RELEASE/first/bin/muxrt" generate "$RELEASE/first" "Hello" 12`.
The suite report records each bundle's policy digest.

## Deliver a measured decoder after qualification

Use AxonMill c40cde5 or later. Build a pair with `--text --keep-exports
--audit-weights` and the measured plan options in the
[qualification workflow](../replays/evidence/graph-checkpoint/measured-qualification/).
Keep the same host installation, deployment and reports. D is the report
directory and LABELS is the corresponding frozen labels archive.

```sh
"$OPTIMIZER" promote-decoder-v2 --details --labels "$LABELS" \
  --selection measured "$D" --candidate measured \
  "$D/vllm-answers.json.gz" "$D/vllm-perf.json.gz" \
  "$D/sglang-answers.json.gz" "$D/sglang-perf.json.gz" \
  --deployment measured "$PAIR/onnx" --bundle-runtime "$HOST" --output "$RELEASE"
```

A rejected candidate exits with status 1 and creates no release directory.
On success, move the directory to a compatible machine and run
`.github/scripts/smoke-decoder-bundle.sh "$RELEASE"` from a MuxRT checkout.
The test uses jq and sha256sum to check the local inventory and policy
before starting two native processes with only the bundled bin on PATH.
These file checks assume a trusted source. Keep the independent evidence
for verification. The native deployment itself requires neither test tool.

## Build a paired BF16 decoder from a local checkpoint

Use a standalone AxonMill optimizer with checkpoint support and a trusted
build environment with PyTorch, Transformers, safetensors, NumPy and ONNX.
AxonMill a57d46c captures the local model forward and checks supported
operations in the resulting graph. SmolLM2 and Qwen3 checkpoints have
been tested with full attention, SiLU and fixed split-half RoPE.
A [custom branch replay](../replays/evidence/graph-checkpoint/forward-capture/)
uses the same worker with a separate output projection and no family identifier.
The two normalized exports use the ordinary graph import interface.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$PWD/bin/muxrt" --checkpoint "$CHECKPOINT" \
  --capacity 64 --output pair
echo '{"id":"demo","model":"graph","task":"forward","input":{"token_ids":[1,8,15],"max_new_tokens":4}}' | bin/muxrt run pair/onnx/deploy.json
```

This example takes token IDs. Use the checkpoint tokenizer to encode text
and decode the returned IDs. Choose a capacity for your context before
building. Use either pair/onnx or pair/pt2 for deployment. Each is complete.
Keep pair.json and both directories for audit. Add `--keep-exports` at
build time only if the original graph files are required for replay.

## Keep one deployment after checking both exports

Use AxonMill's `--single-deployment` with `--checkpoint` or with
`--graph` plus `--peer-graph`. The importer reads both exports and checks
that normalized topology and live BF16 weights agree. Only the primary
graph is packaged. With checkpoint input the primary is ONNX. The output
directory itself contains deploy.json and sources.json. Temporary exports
and the unplanned base can still require additional build space.

Use the original two-package mode above for separate native execution
and release qualification. A source check cannot establish those results.

## Generate text without Python

For decoder-runtime or the full product, add `--text` to the checkpoint
build. Use a trusted checkpoint with tokenizer.json and EOS token IDs.
Each deployment includes its own tokenizer and text.json.
Copy one complete deployment alongside the runtime. The following command
uses the directory containing deploy.json.

```sh
"$OPTIMIZER" decoder-v1 --muxrt "$PWD/bin/muxrt" --checkpoint "$CHECKPOINT" \
  --capacity 128 --stream-turns 16 --text --single-deployment --output decoder
bin/muxrt generate decoder "The capital of France is" 12
```

This produces a greedy continuation of the raw prompt. No chat template
is added. The tokenizer's own special-token processing is enabled and
padding and truncation are disabled. The optional final argument sets
the generation budget, default 16. Generation stops at the first configured EOS and
the displayed text excludes it. Raw greedy requests can pass an array
of vocabulary IDs in `stop_ids`. The final response includes the matched
ID even with `more_generation`. Prompt tokens never trigger a stop.
Omitting the array or passing `[]` retains fixed-budget execution.
Checking stops requires reading each generated ID on the host. During
multi-turn CUDA replay the worker can prepare the next graph while the
previous ID is pending. It checks that ID before launching the graph and
before returning a command result. A stop discards the prepared turn
without running it on the GPU. The prompt
and requested generation must fit the exported capacity.

For interactive output on a recent decoder-runtime, run

```sh
decoder/bin/muxrt generate --stream decoder "The capital of France is" 12
```

The CLI flushes decoded text as it becomes available. One session retains
the KV state, and each continuation returns one new ID. A split UTF-8
character may span several IDs. EOS ends the stream without printing the
stop token. This mode makes an extra host round trip per continuation.
Use the exit status to detect an interrupted or failed stream, since
partial output can already be visible. Use ordinary generation for one
complete response or for tokenizers that rewrite previously decoded text.

For independent prompts in one process, keep stdin open and send one JSON
object per line. Each response is flushed before reading the next request.
The tokenizer and executor stay loaded. Each prompt starts a fresh context
and uses the same EOS and budget rules as one-shot generation.

```sh
bin/muxrt generate --reuse decoder <<'END'
{"prompt":"The capital of France is","max_new_tokens":12}
{"prompt":"The capital of Japan is"}
END
```

Each output line is a JSON object with a single `text` field. EOF ends the
process. An invalid request ends it with an error. Requests run sequentially.

## Measuring graph deployments

With AxonMill 3b65cec or a compatible optimizer, add
`--measure-plans screen.json holdout.json --max-session-mib 512` to a
single-session paired decoder build to select a physical plan before
publication. [Two measured examples](../replays/evidence/graph-checkpoint/paired-plan-selection/)
include the panel format and offline replay command. A comparison may
vary the physical decoder plan with the same direct stream settings,
or vary the stream settings on an identical package. Changing both in
one comparison is rejected. Selection records stay with the primary
deployment and are unnecessary for inference.

With a matching AxonMill build, add `--check-prompts checks.json` to
the measured decoder build for a separate first-token comparison.
The file is a nonempty array of distinct objects containing only
`token_ids`. Keep these prompts separate from timed cases and release
questions. The builder records prompt hashes and greedy IDs in
`decoder-replay-v3` alongside the ranked traces of the timing cases.
The optimizer compares candidates against the seed on both imports.
The extra requests run after timing and memory monitoring finish.

Use matching runtime and builder versions for `muxrt import --graph --measure`.
The builder opens one `muxrt-cuda-probe monitor GPU-…` session next to
the host. The CUDA plugin binds the inventory UUID and reports exact
process bytes, including during warmup and endpoint polling. A probe
from an older release lacks this command. Upgrade the runtime together
with the builder for measurements. Existing model packages remain usable.
Serving does not start the measurement process.

## Other imports and deployment

For checkpoint-backed exports supported by the full builder's installed
providers, use `bin/muxrt import CHECKPOINT OUT --graph SOURCE`.
The graph runtime requires a local checkpoint and a matching exported
graph for this command. The full archive also supports direct checkpoint
import without an export.

For inference, copy the complete deployment directory to a compatible
GPU host with this runtime. The builder, Python, training frameworks and
original export files can stay on the build machine. Use JSON Lines
requests matching the input names and shapes of the deployed graph.

```sh
bin/muxrt run onnx-deployment/deploy.json < requests.jsonl
bin/muxrt stream torch-deployment/deploy.json --reuse < requests.jsonl
```

For a single direct stream with multiple turns enabled, the host can
send a continuation chunk and the next group of steps together when
the worker advertises `input_turns`. Execution still stops at each input
boundary, delta, telemetry event or final output. Older workers keep
the separate input protocol. Tracing, journaling and timed steps bypass
the combined command. Existing packages can be reused. Rebuild the
worker to enable the new command.

This archive excludes checkpoint adapters, model plugins, download recipes
and the chat, image and transcribe commands. Use the full distribution
for those workflows.

## Share a decoder between the direct SDK and service

With AxonMill 6856004 or later, a fixed decoder build can combine
`--stream-turns 16 --max-sessions 3 --batch-size 2`. Direct execution
uses the configured turn limit when a single request runs without tracing.
The shared service continues to schedule individual requests and batch
compatible steps. See the [paired SDK and service replay](../replays/evidence/graph-checkpoint/forward-capture/#one-deployment-through-the-rust-sdk-and-shared-service).

Rust callers can drive a single request with
`Executor::complete_with_input(request, callback)`. The callback receives
the model's partial JSON value and returns a sequenced `InputChunk`.
For example, start a greedy decoder with `max_new_tokens=1` and
`more_generation=true`, then ask for another 17 IDs.

```rust
let result = executor.complete_with_input(request, |partial| {
    println!("{}", partial["token_ids"]);
    Ok(muxrt::InputChunk {
        sequence: 0,
        end: true,
        data: serde_json::json!({"max_new_tokens": 17}),
    })
})?;
```

The executor must be idle. On callback error the SDK cancels the active
request before returning. Discard the executor if cancellation fails.
Use `start`, `step` and `append_input` for manually interleaved sessions.

## Stage a decoder runtime from an offline planner

Both builder packages install `libexec/muxrt-graph/stage-runtime-v1`.
An offline planner supplies a private writable directory containing the
imported decoder, deployment settings and text assets, plus the SHA-256
of the native host used for import.

```sh
libexec/muxrt-graph/stage-runtime-v1 "$STAGE" "$HOST_SHA256"
```

MuxRT copies its own binaries and notices, checks the host digest, then
compares streamed and whole generation on the GPU with only the staged
binaries on PATH. Success writes a `decoder-runtime-v1` receipt to
`runtime.json`. The caller owns cleanup on failure and publishes the
directory only after verifying the receipt. Use a fresh stage for each
attempt. The helper stays on the build machine.

When staging a local preview, the runtime receipt also binds
`sources.json`, `text.json` and `deploy.json`. Run
`.github/scripts/smoke-decoder-bundle.sh "$STAGE"` to check these
files and the plan before the cold and warm generation checks. For
`decoder-sources-v1` the receipt must identify distinct ONNX and Torch
Export sources and name the opposite format as the checked peer.
For `decoder-source-only-v1` it must identify just the planned format.
Both paths check the logical graph and weights against `prefix-plan.json`.
Earlier preview receipts covering only the installed runtime files
remain readable without the additional metadata digests. These consistency
checks assume a trusted bundle and do not reimport either source.

## BF16 export fidelity

Use a matching builder for AxonMill exports that preserve explicit FP32
reductions in Torch Export. The importer accepts both that expression and
the previous unweighted RMSNorm form, including grouped rows. It checks
private intermediate edges, the reduction axis and conversion back to
BF16 before scaling. Both lower to the existing native plan. ONNX keeps
the standard RMSNormalization representation. The export check and native
accuracy check are independent. See the [paired controls](../replays/evidence/graph-checkpoint/capture-fidelity/).

## Exchange a logical graph before choosing a device

Run the source adapter in the MuxRT checkout. The second command needs
only the standalone AxonMill optimizer. Use a matching installed builder
for the third command. Each output must be a new path.

```sh
python3 -Bm builders.graph decoder.onnx ir --export-ir
"$OPTIMIZER" plan-ir-v1 ir plan.json --greedy --prefill-rows 512
"$HOST" import --graph ir deployment --plan plan.json
```

A PT2 source uses the same commands with decoder.pt2. The adapter reads
the live BF16 tensors and publishes graph.json and weights.bin. The
bf16-graph-v1 envelope holds graph, sources, graph_sha256 and weights_sha256.
The graph has version 1, dtype bf16, constants and nodes. Digests bind
the plan to the logical graph (sorted finite Python JSON) and raw weights.
Source names are diagnostic. No deployment manifest, capability mapping,
native bindings or worker is required for the first two steps. The last
step validates the target and produces a native token-ID deployment.
This fixed-shape route does not select measured policies or bundle text assets.

### Prepare data for target-aware planning

An installed builder advertising `libexec/muxrt-graph/target-ir-v1`
accepts `muxrt import --graph SOURCE NEW_DIRECTORY --prepare-ir`.
It writes the same logical data as `--export-ir` and a separate
`target.json` report. The explicitly installed worker inspects the graph.
The report binds supported operations and layouts to digests of the worker,
logical graph and weights. No worker, deployment or prior measurements
are embedded in the planning directory. The preparer never constructs a
deployment manifest. Only physical plan inspection and packaging report
scratch allocation and workspace size. A deployment used as a base must
provide both graph and weight digests in its mapping. Regenerate old
source-name-only mappings from the original export.
The final builder independently
validates the selected plan. For CPU-only normalization use `--export-ir`.
