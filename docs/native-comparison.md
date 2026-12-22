# Native comparison protocol

A release requires working end-to-end inference and parity for every
required workload. Compare unrounded resident times, with equality passing.
Check generation prefill and decode separately in each order. Neither may be
slower. Retain the quality checks and peak memory limits. Missing evidence
stays pending. Microbenchmarks cannot qualify an engine release.

Use one RTX 5060 Ti 16 GB. Record software versions, GPU and driver, model
revision, input hashes, prompts, settings and precision. Use identical
weights (document any layout conversions), input bytes and batch size one.
Disable cross-request response and prefix caches. Use greedy decoding.
Freeze the actual fixture list before timing either implementation.

Record the SGLang revision, entry point and actual execution backend.
Confirm both sides can execute the same checkpoint and workload before
timing. Document fallback paths explicitly. If a matching comparison is
unavailable, mark it pending. Standalone Transformers and Diffusers runs
remain useful for numerical regression only.

| Workload and baseline | Primary resident metric, lower wins | Quality gate |
| --- | --- | --- |
| Qwen3-0.6B BF16, vLLM | Wall time for 128 generated tokens with EOS ignored after a 256-token prompt | In a separate greedy run with EOS enabled, exact normalized short answers on five factual or arithmetic prompts |
| Qwen2.5-Omni-3B Thinker BF16, SGLang-Omni | Wall time for 32 generated tokens with EOS ignored on a paired 112×112 image and four seconds of audio | Correct red and blue identification, JFK transcript word error rate at most 10% excluding framing, both colour and speech identified on joint input |
| Stable Diffusion 1.5 FP16, SGLang Diffusion | Wall time from prompt to host RGB, 512×512, 20 DDIM steps, eta zero, CFG 7.5, empty negative prompt | Identical initial latent per pair, RGB PSNR at least 20 dB and SSIM at least 0.85 on each of three distinct prompts, inspect both outputs for prompt adherence |
| Whisper-tiny FP16, faster-whisper | Wall time to complete transcription of a fixed English audio clip, beam one, VAD off, no timestamps | English word error rate at most 10% on the JFK recording and no more than two percentage points above baseline |

Start resident timing with decoded media in memory before tokenization
or feature extraction. Stop after synchronized host output. Include
detokenization and fully consume lazy iterators. Exclude file I/O for both.
Measure process launch through first usable result separately with local
weights and warm filesystem cache. Run at least five independent pairs
alternating order, with one untimed warm-up after first result and three
resident requests per process. Keep the median of those three per process.
Use 1 minus the ratio of native to baseline medians across pairs. Report
each pair, failures, cold latency, resident latency, completed units per
second and peak GPU memory including child processes with sampling interval.
Record all regressions. Launch time cannot qualify a resident win.

For native graph decoder regression, use the [installed panel](../replays/benchmarks/decoder_panel/README.md). Its historical comparison cannot qualify a new release.

## Dense BF16 streaming comparison

Measure streaming throughput with an independent reference engine.
Send identical token IDs to both engines and require incremental replies.
The historical SGLang 1.0.0 comparison used the following settings.
It disabled reduced BF16 matmul reductions at process start and extended
the scheduler startup report with the active attention implementation,
model dtype, output projection dtype, KV dtype, page size and reduction
setting. It used greedy sampling without prefix reuse or speculation.
The SGLang checker requires a matching 4096-token capacity across four
1024-token slots. The caller verifies one update per token and rechecks
each isolated output against its stream.

Use one engine per process group, alternate launch order and sample
GPU memory during startup and requests. In each panel, measure client
time to all first replies with one-token requests. Count only tokens
delivered after all rows have started for the streamed decode metric.
The historical analysis
uses every burst in the gate, reports paired bootstrap intervals and
recomputes the gains with one burst pair omitted at a time. These
diagnostics do not account for drift across launches. Check the two
launch orders separately.

## Offline search control

AxonMill owns offline search and exports native artifacts as described in
[graph deployment](graph-runtime.md). Use identical inputs for both plans.

Both historical trial
sets include the fixed plan. A smaller workspace can change scheduling
or throughput, so benchmark separately before promotion.

## Installed BF16 stage check

For the Qwen3-4B BF16 fixture, compare isolated and batched replies first.
Run from the repository root with a fresh output directory.

```sh
replays/integration/native_checkpoint.sh "$UNPACKED_RELEASE" "$MODEL" "$OUT"
```

This checks correctness only. The timing rules below describe the archived benchmark.

The first-output proxy includes the first token. Decode starts once all
streams have emitted a token. Check both orders independently. Exit 1 with
a completed failing report means parity was missed. The report records the
archive digest and binds host and worker hashes to the stock descriptor
with four sessions. Calibrated deployments use the separate default check.
For replay, use the same archive and inputs with the saved json.gz tree.

## Calibrated archive stage check

Keep the unmodified control separate and use a fresh cache per reference.
The following settings describe the archived calibration experiment.

Calibration uses four prompts from seed 94724631 and 64 generated tokens.
The checker regenerates that schedule, checks the release binaries and
descriptor, verifies the chosen sample and recomputes the smallest charge
inside the band when requested. It rejects using the calibration seed for
the measured panel. The tolerance never relaxes the performance, accuracy
or sampled memory gates. Keep the calibration and trial JSON files.
The prepared bundle and timing cache are disposable after verification.

## Reproduce the installed archive comparisons

Use a trusted main archive and matching graph builder from the same commit.
The installed host runs the SDK directly via `muxrt stream` for resident text requests.
for copies of the checkpoints. Keep results separate from temporary caches.
Media results below refer to archived experiments.

Use the [frozen speech conversion](../replays/evidence/whisper-tiny/README.md)
and [image fixtures](../replays/evidence/sd15/README.md). The image check
uses pinned Diffusers outputs for numerical regression only. The shared
image must also match the isolated image from this build. The two resident
comparisons use all five alternating pairs, the median of three warm
requests per process and the median of the five process peaks. The checker
recomputes normalized answers and word error rates from the raw outputs.
Every raw process record contains a digest of the exact environment
file, including a unique measurement series ID. Keep that file byte-for-byte.
The audit checks the physical GPU identity from NVML against both graph
frontends, the installed worker digests, the text checkpoint recipe and
stream host, the converted speech weights and the pinned audio fixture.
The mixed service records the fixed-memory readiness receipt for each
instance after all responses. Its response_seconds excludes the subsequent
inspection and shutdown. Compare the reservation with the sum of driver
usage at readiness and the outstanding margin. The backed bytes are the
physical pool allocation. Neither quantity substitutes for process peak
sampling during the paired trials.

The audit rechecks recorded file and mixed-service outputs, image phase sequences
and reported image scores. Recomputing scores from pixels still requires
the live reference replay. Digest matching detects accidental mixing and
does not authenticate untrusted reports. Legacy unbound series remain
readable with `bound: false` and cannot pass `--require-pass`.

Its exit status covers only these two resident comparisons and prerequisites. Staged generation
throughput, SGLang, SGLang-Omni and SGLang Diffusion require separate runs.
