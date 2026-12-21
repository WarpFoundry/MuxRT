# MuxRT native chat preview

Use a Linux x86-64 PC with a single NVIDIA GPU (compute capability 8.0 or newer),
a compatible driver and its NVIDIA Management Library (`libnvidia-ml.so.1`).
Keep `bin/muxrt-cuda-probe` beside `bin/muxrt`. The probe reads device
inventory and available memory directly from the driver. An offline chat
with a cached recipe needs no command-line GPU tools. Initial downloads
still use curl. The packaged worker contains the CUDA runtime and PTX. The driver compiles the PTX on first use. Allow 3 GiB of
free GPU memory for the default model. Keep `bin/` and `plugins/` together.
There is no Python environment or server to start.

## Ask a question

From the unpacked directory, run

```sh
bin/muxrt chat @default 'What is the capital of France? Answer in one word.' 16
```

The first call uses curl to fetch about 1.52 GB of data from the
[official Qwen3-0.6B checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca).
The manifest pins SHA-256 for the configuration, tokenizer and BF16 weights.
No checkpoint code runs. For a different download route use
`MUXRT_MODEL_SOURCE=modelscope bin/muxrt chat @default '中国的首都是哪里？' 16`.
The same hashes apply. Weights are subject to their publisher's license.

Successful downloads are cached for offline reuse. The default object store
is under `$XDG_CACHE_HOME/muxrt/.muxrt-cache` or `~/.cache/muxrt/.muxrt-cache`.
Set `MUXRT_CACHE` to a private absolute directory on a disk with enough
space to share the store with the service. For local imports the store can
need one extra copy of the weights. It uses hard links within the cache.
If a previously cached object fails verification, remove the reported object
from your private cache and retry.

## Optional Qwen3-4B acceleration

Start with the original BF16 weights. On Blackwell with NVFP4 support
you can then try the independently quantized checkpoint.

```sh
bin/muxrt chat @qwen3-4b-bf16 'What is 2 + 3?' 16
bin/muxrt chat @qwen3-4b-nvfp4 'What is 2 + 3?' 16
```

The installed recipes pin [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)
and [llmat/Qwen3-4B-NVFP4](https://huggingface.co/llmat/Qwen3-4B-NVFP4/tree/cb5ea585852382b572e1dc0e457329289aba261f)
by revision and file digest. Downloads are about 8 GB and 3.6 GB respectively.
Unset `MUXRT_MODEL_SOURCE` for these Hugging Face recipes.
You can also use either name with `muxrt import`. For a local path starting
with an @ sign, prefix the path with `./`.

Both recipes use the same installed plugin. For Qwen3-4B BF16, new
imports select full intermediate reductions when the full-window
plan and cuBLAS math-mode support are available. Look for
`options.bf16_reduction` set to `full` in the resolved plan.
NVFP4 and the smaller default model omit this option. Existing
imports keep their packaged policy. Reimport to pick up this change.

On SM120 with cuBLAS, BF16 imports can offer optional decode caches.
For Qwen3-4B, the default gate caches for 18 and 36 layers add 1,296
and 2,592 MiB. A full projection cache can add 5,252 MiB over the base
instead. With full BF16 reduction, the host can use spare memory for
individual gate layers after regular upgrades for all models. Inspect the plan
with `bin/muxrt resolve PATH/TO/deploy.json`. A selected cache appears
as `options.muxrt_resident_layout`. The choice lasts for that deployment.
If another application takes the memory before activation, startup can
still fail. Reopen the deployment to sample available memory again.
Earlier imports keep their bundled workers. Import again into a fresh
directory to use the new layouts. NVFP4 uses separate fused kernels.

Check which optional math libraries the installed worker can load.

```sh
plugins/qk-norm/worker --check-libraries
```

The three flags report symbol availability for BF16 GEMM, full BF16
reductions and NVFP4 GEMM. This check does not initialize a GPU.
The system loader takes priority. If it cannot load the library, MuxRT
tries the `lib64` and `lib` subdirectories of absolute `MUXRT_CUBLAS_ROOT`
and `CUDA_HOME` prefixes, then the user directory below, then
`/usr/local/cuda`. For a private installation, copy the matching
`libcublas.so.13` and `libcublasLt.so.13` from a trusted local CUDA 13
installation into `${XDG_DATA_HOME:-$HOME/.local/share}/muxrt/optional/cublas-13/lib/`.
Use the same environment for import and execution. Reimport after changing it.

The BF16 Qwen3-4B worker can use a system installation of cuBLAS 13
when the package was built with cuBLAS headers. Keep the library
available during import and execution. Without it, new imports use
the original CUDA path. The default Qwen3-0.6B model needs no cuBLAS.

An experimental Qwen3-4B NVFP4 profile accepts prepacked compressed-tensors
weights with 16-value scale groups, local activation quantization, matching
global scales for fused projections and a BF16 output head. KV stays BF16.
Use a CUDA 13 build with cuBLASLt headers on a compatible GPU (tested on
an RTX 5060 Ti). Make `libcublasLt.so.13` available during import and execution. Missing support fails explicitly. You can also supply a local
checkpoint directory to the same chat command. The engine does not quantize
BF16 checkpoints.

## Use local files offline

Pass a directory containing `config.json`, `tokenizer.json` and either
`model.safetensors` or `model.safetensors.index.json` with all its shards.

```sh
bin/muxrt chat ~/models/Qwen3-4B 'What is 2 + 3?' 16
printf 'Hello\nWrite a haiku\n' | bin/muxrt chat ~/models/Qwen3-0.6B - 64
```

Each line starts an independent request on the same loaded instance. The
optional final argument limits new tokens (default 64). Generation is greedy.
Allow up to 1,024 positions for the formatted prompt and decoding. Long inputs
are rejected. The command prints the decoded result after generation.

The dense text profiles have been tested on Qwen3-0.6B, Qwen3-4B (allow 10 GiB)
and SmolLM2-135M-Instruct. The BF16 profiles use standard RoPE,
SiLU, head size 64 or 128 and compatible chat markers. Hybrid Qwen3.5,
MoE and unsupported quantization formats require other plugins.
Check the tokenizer and chat format before using a related model.

## Ask about an image or audio

The removable Omni profile supports the BF16 Qwen2.5-Omni-3B Thinker.
Use the original checkpoint directory, including its tokenizer and shard
index. Allow 10 GiB of GPU memory. One request per instance can include
one image, one recording or both. Replies are text. Video and speech
synthesis are outside this profile.

With FFmpeg on PATH the CLI accepts a PNG or JPEG and a WAV, FLAC or
MP3 file directly. It scales to 112 × 112, resamples to 16 kHz mono and
pads the last incomplete 40 ms of audio with silence. Recordings longer
than four seconds are rejected. For example, from the archive run

```sh
bin/muxrt chat ~/models/Qwen2.5-Omni-3B 'Describe the image and recording.' 64 --attach image photo.jpg --attach audio voice.wav
```

Without FFmpeg, use `--attach rgb photo.rgb` for packed RGB8 at 112 × 112
and `--attach pcm voice.pcm` for mono signed PCM16LE at 16 kHz, from 40 ms
to four seconds in multiples of 40 ms. Use each input slot only once.

Omit either attachment to run just the other modality. Use matching
prompts. New imports use the installed plugin. Previously prepared packages
retain their original worker.

## Transcribe a short English recording

Use the original multilingual OpenAI Whisper-tiny directory. Include
`config.json`, `generation_config.json`, `preprocessor_config.json`,
`tokenizer.json` and `model.safetensors`. The worker converts FP32 weights
to FP16 once during loading. Each request accepts up to 30 seconds of audio, with
greedy English transcription and plain text output without timestamps.

```sh
bin/muxrt transcribe ~/models/whisper-tiny recording.wav
```

WAV, FLAC and MP3 use FFmpeg on PATH. To run without FFmpeg, use a
`.pcm` file containing mono signed 16 kHz PCM16LE. For the service, send
task `transcribe` with input field `pcm_base64` containing standard padded
Base64 of those same PCM bytes. The response includes `token_ids` for
the original tokenizer and a `truncated` flag. Do not send a WAV header
inside the raw payload. Longer recordings must be split before use.

To transcribe two recordings concurrently, import the checkpoint into
a new directory and send two `transcribe` requests with distinct IDs
as one JSON array through `muxrt run`. The service encodes each input
separately, then shares decoder turns when both recordings have the
same decoder position. Match replies by ID. The shorter recording may
finish first. The native worker reserves space for both recordings at
load time. Existing imports retain their original worker and limits.
Without a step budget, the plugin returns control after at most four
decoder tokens or as soon as either recording ends. With a step
budget each decoder turn advances by one token.

For repeated requests, `muxrt transcribe MODEL -` holds the model in memory.
Write a little-endian 32-bit byte count followed by that many raw PCM bytes
per recording to standard input. Read one JSON line with `text` and
`truncated` for each request. Each recording starts with fresh decoder
state. Exact all-zero PCM returns empty text. Other quiet or noisy
recordings may still yield words. Close the input stream to end the process.

## Generate a 512 × 512 PNG from text

Use a local Stable Diffusion 1.5 directory with `model_index.json`, tokenizer
files, scheduler, UNet, VAE and CLIP configs, and the three original
`*.fp16.safetensors` component files. The tested checkpoint revision is
`stable-diffusion-v1-5/stable-diffusion-v1-5@451f4fe16113bff5a5d2269ed5ad43b0592e9a14`.
Run this from the extracted archive with about 4.5 GiB of GPU memory free.

```sh
bin/muxrt image ~/models/stable-diffusion-v1-5 \
  "A watercolor of a lighthouse beside the sea" lighthouse.png 20 43
```

The last two arguments are optional DDIM step count (1–100, default 20)
and unsigned 32-bit seed (default 42). The CLI preserves existing files.
The seed sets the native random stream. To compare engines use the same
initial noise array, since generators differ. The plugin accepts the
`text-to-image` task through import/run with `prompt`, optional
`negative_prompt`, `guidance` (1–30, default 7.5), `steps` and either
`seed` or 16,384 CHW `noise` values. Prompt tokens after the first 75
are truncated. The output is unfiltered RGB. This profile has no image
safety classifier and runs one session per instance.

## Generate an unconditional 32 × 32 image

The DDPM plugin runs Google's original ddpm-cifar10-32 UNet with deterministic
DDIM updates. It supports 1–50 steps. Each step yields to the scheduler.
This checkpoint takes noise or a seed, without a text prompt. Place
`config.json`, `scheduler_config.json` and `diffusion_pytorch_model.safetensors`
in a folder named `ddpm-cifar10-32`. The last command uses optional jq to
convert the interleaved RGB byte array to a plain PPM file.

```sh
bin/muxrt import ~/models/ddpm-cifar10-32 image-model
echo '{"id":"sample","model":"ddpm-cifar10-32","task":"diffuse","input":{"steps":50,"seed":42}}' | bin/muxrt run image-model/deploy.json > image.json
jq -er '"P3", "32 32", "255", (.ok.rgb[]|tostring)' image.json > image.ppm
```

## Choose Qwen3 capacity at import

The bundled Qwen3 BF16 and 4B NVFP4 profiles default to two sessions
and 1024 tokens per session. Choose 2 or 4 sessions and 1024, 2048 or
4096 tokens per session. Both options are independent. For example,

```sh
bin/muxrt import @qwen3-4b-bf16 ./local-4b --max-sessions 4 --context-tokens 4096
bin/muxrt resolve ./local-4b/deploy.json
```

Use `@qwen3-4b-nvfp4` in a separate directory for quantized weights.
Both use BF16 KV. Four 4096-token sessions reserve 2304 MiB for KV
alone. Check the resolved memory plan before starting the worker.
The settings apply only to this directory. Import again into a new
directory to change them. The installed plugin checks supported limits.

## Limit memory for a native deployment

Run `bin/muxrt resolve ./local-4b/deploy.json` and find the GPU pool
under `compute_devices[queue].pool_domain`. Use that exact key from
`devices` in the top-level `memory_limits_mib` map of deploy.json.
For example, replace the illustrative domain below with the local ID.

```json
{
  "memory_limits_mib": {"cuda:GPU-example": 10000},
  "models": [{"device": "gpu", "path": "package", "prewarm": false}]
}
```

Resolve again and check `devices` and the selected layout. Each positive
integer limits the whole memory domain across all models and queues that
share it. Unknown domains fail resolution. A limit above detected capacity
cannot increase it. Omitted domains retain their discovered budgets.
The host uses these limits for target selection, calibration, optional
layouts and admission. Live free memory can reduce usable capacity further.
This is a planning budget, not a driver-enforced process limit. Existing
running instances and previously resolved catalogs keep their own budgets.

## Optional layout calibration

For a single native model with optional resident layouts, supply one
representative deterministic batch within the imported session limit.
The deployment directory must be writable for a temporary catalog.

```sh
printf '%s\n' '[{"task":"generate","input":{"input_ids":[1,2,3,4],"max_new_tokens":16}},{"task":"generate","input":{"input_ids":[1,2,3,5],"max_new_tokens":16}}]' > batch.json
bin/muxrt tune ./local-4b/deploy.json batch.json
bin/muxrt resolve ./local-4b/deploy.json
```

To check a trusted answer during calibration, add `expected_output` to
the job alongside `task` and `input`. Supply the complete JSON value
inside the service's final `ok` field. For instance, a one-token reference
may look like `{"token_ids":[32]}`. Use the expected token for your actual
prompt and checkpoint. Omit the field for jobs without an external reference.
An explicit `null` expects a JSON null.

The host checks the warmup and each timed pass before saving any layout
timings. A mismatch aborts the run and preserves the previous timing record.
References stay in the calibration client and are omitted from worker
requests and timing records. Rerun calibration after changing references.
This check applies only to the supplied jobs. Cross-layout equality checks
still apply to all jobs.

To represent different input lengths, output lengths or concurrency levels,
pass a JSON object in the same file instead. Use positive integer counts
for the expected number of batches over a common period across models.
For example, this mix represents eight solo requests and two pairs.

```json
{
  "batches": [
    {"count": 8, "jobs": [
      {"task": "generate", "input": {"input_ids": [1,2,3,4,5,6,7,8], "max_new_tokens": 4}}
    ]},
    {"count": 2, "jobs": [
      {"task": "generate", "input": {"input_ids": [1,2,3], "max_new_tokens": 32}},
      {"task": "generate", "input": {"input_ids": [1,2,4], "max_new_tokens": 32}}
    ]}
  ]
}
```

### Calibrating one model in a shared deployment

Use the same deployment file for calibration and resolution. In a
multi-model deployment, add the exact model name in the workload object
beside `batches`. Read it from `plans[].model` in the resolved catalog.
It must identify one plan uniquely. A job array without a selector
continues to work for a single deployment entry.

```json
{
  "model": "my-model",
  "compare_profiles": true,
  "batches": [
    {"count": 1, "jobs": [
      {"task": "generate", "input": {"input_ids": [1,2,3,4], "max_new_tokens": 16}}
    ]}
  ]
}
```

```sh
bin/muxrt tune shared/deploy.json foreground.json
bin/muxrt tune shared/deploy.json background.json
bin/muxrt resolve shared/deploy.json
```

Run once per model whose layout or opening decisions need calibration.
Only the selected model runs in each trial. The host subtracts peer
peaks in the same memory pool before choosing candidate sizes. A linked
compact profile supplies the peer's minimum peak, even if the peer has
yet to be tuned. This lets either model be calibrated first. The
resolver checks measured alternatives together and can reject an upgrade
that would leave insufficient capacity for another plan. Peers without
prewarming also count. These isolated measurements exclude queueing
behind other models. Check deadlines again on the shared service.

Each invocation replaces only the selected plan's timing record on
success. Use the same cache for all invocations. Single-model and
shared deployments with identical plan identities reuse the same timing
record. Rerun calibration to measure larger layouts after capacity grows.

### Calibration checks and ranking

To validate extra requests without adding their latency or frequency to
the ranking, add an optional top-level `checks` array beside `batches`.
Each entry is a nonempty array of jobs within the imported session limit.
Supply an explicit `expected_output` for every check job. For example,
a check for a deterministic package returning JSON null would use
`"checks": [[{"task":"test","input":1,"expected_output":null}]]`.
Use the task and output format of the actual package.

Every calibration service, including a limited-opening trial, runs each
check batch once after its last timed pass. Checks use the same worker
without requesting traces. They do not select opening boundaries, add
samples or change the reported batch width. Any failed check aborts
publication of the entire layout timing report. Previous layout records
remain usable. Checks do not roll back a worker's internal kernel caches
or run again when a cached layout is loaded. Supply the checks on each
new calibration. They test only the specified inputs and candidate runs.

Each fitting regular layout runs in a fresh service, along with the
highest fitting [intermediate layout](model-packages.md#optional-native-resident-layouts)
when it exceeds the largest fitting regular tier or no regular upgrade fits.
For a calibration-only boundary the host also tries a lower-cost fallback
near the midpoint when available. Each batch gets one warmup
and five measured passes regardless of count. Every output must match
the corresponding base output. A changed output or failed run aborts
the update.
The latest successful batch replaces the timing record for that plan
and device in the current execution mode under `layout-timings` in the local cache.
Use the same `MUXRT_CPU_PLACEMENT`, `MUXRT_COOPERATIVE_YIELD` and
`MUXRT_CUDA_GRAPH_TRANSFERS` settings for tuning, resolving and serving.
Switching modes keeps the other records available. Recalibrate once after
upgrading from a build that omitted these settings. CUDA memory profiles
also need a fresh measurement because graph transfers affect staging buffers.
The record contains
a key, layout IDs, batch widths and timings. For a mix, each sample's
`batches` contains the per-batch median-pass measurements in input order.
The outer `batch_width` is the maximum width. Outer durations are sums
of each measured duration multiplied by its count. The original array
format still represents one batch with count one. Repeat after workload
changes. The planner does not infer frequencies from live traffic.

If small completion differences are acceptable, add
`"completion_slack_pct": 1` at the top level beside `batches`.
The host first applies any strict phase checks, then finds the lowest
weighted deadline overrun. Among layouts with that overrun, it groups
completion times up to 1% above the fastest measured total. Within that
group it prefers the shortest weighted time until all first outputs arrive.
For example, with a 500 ms best total, 505 ms qualifies and 506 ms does
not. Zero only breaks exact completion ties. Omission preserves the
original objective. Use a nonnegative integer and choose the tolerance
from the workload's latency requirements.

For a memory-constrained service add `"prefer_memory": true` alongside
`completion_slack_pct`. For example, with a tolerance of 2% and a
fastest total of 500 ms, the host chooses the smallest resident grant
among eligible layouts completing within 510 ms. A lower-charge profile
may win even when the original profile already meets this limit.
The tolerance applies after the phase and deadline checks. Setting the
flag without a tolerance is rejected. The default still favors earlier
first output. Check first-output latency on held-out requests, since
a cheaper layout can take longer to start.

With memory preference, `muxrt tune` also reports `charges` in trial
order (primary samples, alternate base, alternate layouts). Each entry
identifies the profile, layout and pool resident MiB. These are planned
reservations. Measure live process peaks separately. Resolution always
recomputes grants from the catalog. The diagnostic charges are excluded
from the timing cache.

The host compares measurements across both profiles when
`compare_profiles` is enabled. The threshold stays anchored to the same
calibration even if some layouts become unaffordable. The planner can
fall back to a slower eligible tier under pressure. This preference
neither guarantees live latency nor enforces an individual decode speed.
Raw timings and opening decisions stay unchanged. The setting can be
combined with `require_phase_gains` but is mutually exclusive with
`balance_phases`.

Set `"balance_phases": true` beside `count` and `jobs` to give first
output and the remaining work equal relative weight in layout selection.
After opening selection the host divides each independent phase median
by the corresponding median of the original base. The mean of the two
ratios scales the base batch completion time, then the host applies
`count`. The same score guides shared memory allocation across plans.
If either base median is zero, that batch keeps completion-time ranking.
The report retains raw times. Deadline overruns still take precedence,
and opening selection still uses measured completion and overruns.
This mode allows a slowdown in one phase if the other improves enough.
It can be combined with the strict gate below.

For a batch with multiple output steps, set `"require_phase_gains": true`
alongside `count` and `jobs` to require a strictly shorter first-output
interval and a strictly shorter remaining interval before spending extra
resident memory. Each marked batch compares its own median-completion
pass with the calibrated base layout after opening selection. Both
intervals must also improve when measured independently by their
medians over the five timed passes. The report stores this second
check in `phase_medians`. The two medians may come from different
passes. By default the observed completion and overrun determine
ranking. A tie on either check disqualifies the upgrade, even if
it meets more targets. Repeat calibration for older strict reports
that lack these medians. The resolver ignores those reports.
A base interval of zero cannot be improved. Leave the flag off for
single-output batches. Other batches still contribute to ranking.
The default is false. This compares service intervals within MuxRT,
including any overlap, and does not measure isolated GPU kernels.

To include an equivalent lower-memory profile, add
`"compare_profiles": true` next to `batches`. This requires an unpinned
local deployment with a package-declared, device-compatible alternative.
Reimport with an updated plugin if the package predates this declaration.
Both profiles must fit the configured budget separately. The original
base and optional layouts remain in `samples`. The alternative base appears in
`smaller_profile`. Its fitting layouts appear in `smaller_layouts`
when present. Each profile has its own layout IDs and intermediate
boundary. All runs use the same output references and opening trials.
The resolver compares absolute resident costs across the two profiles
and reserves the selected base peaks before allocating shared surplus. A mismatch aborts calibration without replacing the
previous report. Only timings and the cache key are saved.

Each batch marked `require_phase_gains` also constrains the smaller
profile. Without that flag a longer first-output interval can be offset
by faster completion. Check `plans[].profile` and
`plans[].options.muxrt_resolution.layout_timing` after resolution.
Explicitly setting a deployment profile disables this comparison.

To give a latency-sensitive batch precedence in layout selection, add
an optional positive integer `"completion_target_us": 120000` alongside
its `count` and `jobs`. This example targets 120 ms from service acceptance
of the earliest request to completion of the last request in that batch.
For each measured batch the planner computes
`count * max(0, median_completion_us - completion_target_us)`.
An optional positive integer `"first_output_target_us": 6000` adds
`count * sum(max(0, request_wait_us - 6000))` from the same median
completion pass. Each request waits from its own acceptance until the
first token-producing step or completion. Missing targets contribute
zero overrun.

To limit the time a background model occupies a shared queue between
scheduling opportunities, add a positive integer such as
`"continuation_target_us": 3000` to its batch. A useful starting point is
the foreground model's resolved `opening_slack_us` for the relevant task.
The planner adds `count * max(0, continuation_p95_us - continuation_target_us)`
to the same overrun score. This is a soft layout preference. It does
not split a running kernel or impose a hard deadline.

For a workload object, `tune` records `continuation_p95_us` when available
even if no target is specified. In the median-completion pass, the host
counts positive-duration turns dispatched after all first outputs,
including those starting at the same microsecond as the last first output.
A shared turn counts once, from dispatch through its last receipt. The
statistic uses the nearest-rank 95th percentile of those durations.
A batch with an explicit target needs a measurable continuation on each
candidate. A one-output batch typically has none. Failed calibration
leaves the previous report intact.

Check `plans[].options.muxrt_resolution.opening_contention` after
`resolve`. When a selected peer on the same compute queue has a
continuation P95 longer than the task's waiting budget, this field names
the peer with the largest measured P95 and gives the excess in microseconds.
This compares a full turn against the waiting budget. Actual arrivals can
wait for only part of a turn or queue behind additional work. Absence of
a warning does not prove the target will hold. Older timing records with
no continuation samples are ignored for this check.

For tasks with a first-output target on a batch eligible for wider
opening, tune repeats the workload in a second service per layout
with expansion disabled for those tasks. It compares both measurements
in `opening_trial` for each eligible batch of the task, including batches
without targets. Eligible batches contain one task, fit the declared
input range and exceed the initial width within the step limit. The
host tries each observed maximum input length as a cutoff, including
the option to disable expansion. Ties favor wider ranges. The chosen
rule applies to all traffic for that task. Mixed batches may behave
differently. Check completion time as tighter limits can increase it.

To bound the completion cost of opening fewer requests together,
set `"max_opening_slowdown_pct": 7` alongside `count` on an eligible
batch. This allows the narrower opening only if its median completion
time is at most 107% of the expanded time on the same layout. Use
zero for no measured increase or omit the field for no limit.
The value must be an unsigned 32-bit integer. At least one eligible
batch of the same task must have a first-output target. The CLI
rejects a constraint it cannot measure.

The planner checks each protected batch independently before ranking
cutoffs. Even a low-frequency batch can rule out a cutoff, since all
shorter inputs share the expanded range. The limit applies to the
calibration sample on that layout. Live latency can vary and a different
layout can have a different baseline.

Opening calibration also works when only the base layout fits or
the worker provides no alternative layouts. The native plan must
declare a fixed memory budget on one queue and a wider opening rule.
Use a mix with a first-output target on at least one eligible batch.
For a plan with an initial width of two and a step width of four,
the following example compares opening three requests together with
opening two first. Choose a target based on your latency budget.

```json
{
  "batches": [
    {"count": 1, "first_output_target_us": 32000, "jobs": [
      {"task": "generate", "input": {"input_ids": [1,2,3,4], "max_new_tokens": 4}},
      {"task": "generate", "input": {"input_ids": [1,2,3,5], "max_new_tokens": 4}},
      {"task": "generate", "input": {"input_ids": [1,2,3,6], "max_new_tokens": 4}}
    ]}
  ]
}
```

When resolution retains an expanded opening trial with a first-output
target, it publishes `plans[].opening_slack_us` by task. Each value is
the target minus the selected first-output time, floored at zero. The
smallest value across qualifying trials applies throughout that task's
retained expansion range. A disabled expansion produces no hint.

Interactive policies prefer smaller waiting budgets among simultaneous,
otherwise tied fresh requests on the same warm queue. Matching inputs
with a hint precede unhinted inputs. Explicit scheduling deadlines,
priority ranks and older cohorts retain precedence. Ambiguous placement
prevents this comparison. Measured interactive mode can use observed
turn costs to break remaining ties. Round robin ignores the hint.
No request priority changes, and reaching the target does not cancel
or reject a request. Regenerate resolved catalogs to pick up the hint.

A single sample with `layout: null` and paired opening timings applies
only to the base layout. A valid calibration limits the plan to measured
layouts even if more memory becomes available. This preserves output
checks and opening decisions when calibration ran under memory pressure.
Run tune again with more free memory to qualify additional layouts.
The base peak must still fit. Calibration cannot increase the memory
grant or the package's opening limit.

With complete calibration the planner minimizes summed overrun first.
By default it minimizes weighted completion time second. The optional
phase and completion preferences above change how equal overruns are
ranked.

This is a deployment preference based on medians. Live request priorities,
deadlines and the admission budget remain unchanged. A selected plan may
still exceed a target. Re-run tune after changing targets, including when
removing one. Cached reports without targets remain valid. A measured
upgrade must improve on every cheaper eligible measurement under the same objective.
If a plan lacks a valid report and has an affordable upgrade, the pool
falls back to rounds and cannot ensure a global optimum.
Inspect `plans[0].options.muxrt_resolution.layout_timing` for the
selected sample. A null layout means the base configuration.
To calibrate several models for a shared deployment, tune each one
separately using the same package paths, device, cache directory and
scheduler settings as the joint deployment. With complete measurements,
[shared memory allocation](model-packages.md#optional-native-resident-layouts)
compares the objectives above across all affordable layout combinations.
The first-output interval ends when every request has produced output.
The remaining interval ends at batch completion. Both come from the
median pass of each batch and can overlap different requests' execution phases.
Optimizing completion alone can trade a slower first output for a faster tail.
Check both intervals before accepting a performance change.

## Use the scheduler

```sh
bin/muxrt import ~/models/Qwen3-0.6B ./local
echo '{"id":"demo","model":"Qwen3-0.6B","task":"generate","input":{"input_ids":[9707,11,1879,358,646,1520],"max_new_tokens":8}}' |
  bin/muxrt run local/deploy.json
bin/muxrt serve local/deploy.json ./muxrt.sock
```

For incremental generation in the bundled dense plugin, set
`input.stream` to true. Use the same request on the Unix socket or
through the line-oriented service.

```sh
echo '{"id":"s","model":"Qwen3-0.6B","task":"generate","input":{"input_ids":[9707,11,1879],"max_new_tokens":8,"stream":true}}' |
  bin/muxrt run local/deploy.json
```

Each non-final token produces a line with the request `id` and
`delta` containing a zero-based `index` and `token_id`. Keep reading
until the final `ok` or `error` for that ID. The last token arrives in
`ok.token_ids`, which contains the whole sequence. Append only the
unseen suffix. A one-token response has no intermediate lines. Updates
for concurrent requests can interleave. Without `stream` the service
returns the usual single response. Other plugins define their own
update payloads and opt-in settings.

Import writes a deployment and a package into a new directory. It links to
the original checkpoint, so keep that directory available. The SDK and
scheduler accept token IDs and return token IDs. Use the matching tokenizer.
Multiple deployment rows can share the service on one GPU. Stop the foreground
service with Ctrl+C. Use a private socket directory.

### Run two checkpoints on one GPU

From the extracted archive, start with a new directory and two local
checkpoints. This example keeps both models resident while processing
two requests. Each input encodes “The capital of France is” with the
corresponding tokenizer.

```sh
mkdir -m 700 pair
bin/muxrt import ~/models/Qwen3-0.6B pair/first
bin/muxrt import ~/models/SmolLM2-135M-Instruct pair/second
cat > pair/deploy.json <<'JSON'
{"models":[
  {"path":"first/package","device":"gpu","prewarm":true},
  {"path":"second/package","device":"gpu","prewarm":true}
]}
JSON
bin/muxrt run pair/deploy.json <<'JOBS'
{"id":"a","model":"Qwen3-0.6B","task":"generate","input":{"input_ids":[785,6722,315,9625,374],"max_new_tokens":8}}
{"id":"b","model":"SmolLM2-135M-Instruct","task":"generate","input":{"input_ids":[504,3575,282,4649,314],"max_new_tokens":8}}
JOBS
```

Match replies by request ID. To keep both instances available after the
input stream closes, start `bin/muxrt serve pair/deploy.json pair/muxrt.sock`
instead of the one-shot run. Use a private directory for the socket.

## Change plugins

Each directory under `plugins/` contains a profile and an executable named
`worker`. Only install trusted code. Set `MUXRT_MODEL_PLUGINS` to replace
the discovery root. Move a profile outside that directory to disable it for
new imports. Ambiguous profiles and unsupported architectures fail explicitly.
Previously imported deployments keep their own worker copy.

## Optional offline graph import

Extract the matching muxrt-graph-builder archive next to the original archive
into the same parent directory. Activate a trusted Python virtual environment
with ONNX for .onnx or Torch for .pt2. The standalone graph command accepts the supported BF16 subset.
The importer runs python3 in isolated mode and uses the bundled CUDA worker.

```sh
bin/muxrt import --graph model.onnx new-directory
bin/muxrt run new-directory/deploy.json < requests.jsonl
```

Add `--plan plan.json` to import a matching external prefix plan. For deployment,
copy the complete generated directory and the original host distribution.
The graph builder under libexec/muxrt-graph can be removed after import.

### Use one resident SDK session

The native host can run one plan directly. With `--reuse` it processes
requests sequentially until EOF. If the deployment contains multiple
plans, use `bin/muxrt resolve new-directory/deploy.json` and pass the
chosen plan ID after the deployment path.

```sh
bin/muxrt stream new-directory/deploy.json --reuse < requests.jsonl
```

Each input line is a request or a continuation. For example, a greedy graph
with a compatible vocabulary and at least six rows can pause after one ID
and accept three more generation steps.

```jsonl
{"id":"a","model":"graph","task":"forward","input":{"token_ids":[1,8,15],"max_new_tokens":1,"more_generation":true}}
{"sequence":0,"end":true,"data":{"max_new_tokens":3}}
```

Wait for a `partial` reply before sending a continuation. The final `ok`
contains all generated IDs. Start the next request only after that reply.
Without `--reuse` the command exits after the first complete request.
Invalid input ends the process with a nonzero status. Use `muxrt run` or
`muxrt serve` for shared scheduling.

### Import an exported DDPM step

For a trusted FP32 DDPM CIFAR-10 32 checkpoint, install the native DDPM
plugin and graph builder on the build machine. Use Python 3.11 or later
with NumPy, safetensors and the source framework. Choose a new destination.

```sh
bin/muxrt import "$CHECKPOINT" image-model --graph denoiser.onnx
echo '{"model":"ddpm-cifar10-32","task":"diffuse","id":"image","input":{"seed":123,"steps":7}}' | \
    bin/muxrt run image-model/deploy.json
```

The model name is the checkpoint directory name. Use `denoiser.pt2` for
Torch export. An optional `--plan FILE` accepts matching implementation
choices. The package contains its own copy of the checkpoint files and the
installed native worker. The source export, checkpoint, graph builder and
plugin directory are unnecessary when running this deployment.
