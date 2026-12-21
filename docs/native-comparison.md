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

## Dense BF16 streaming comparison

In addition to the batch-one protocol above, use the
[streaming client](../replays/benchmarks/native_stock/client_burst.py)
for stage throughput. The default reference is vLLM. Pass `--sglang`
to use the [SGLang adapter](../replays/benchmarks/native_stock/client_sglang.py).
These programs run in the benchmark environment. Neither reference engine
is a dependency of the MuxRT worker.

The adapter targets SGLang 1.0.0. It starts one scheduler through the
Python Engine entry point and sends token IDs with incremental streaming.
It disables reduced BF16 matmul reductions at process start and extends
the scheduler startup report with the active attention implementation,
model dtype, output projection dtype, KV dtype, page size and reduction
setting. It uses greedy sampling without prefix reuse or speculation.
The SGLang checker requires a matching 4096-token capacity across four
1024-token slots. The caller verifies one update per token and rechecks
each isolated output against its stream.

Use one engine per process group, alternate launch order and sample
GPU memory during startup and requests. In each panel, measure client
time to all first replies with one-token requests. Count only tokens
delivered after all rows have started for the streamed decode metric.
The [checker](../replays/benchmarks/native_stock/check_client_burst.py)
uses every burst in the gate, reports paired bootstrap intervals and
recomputes the gains with one burst pair omitted at a time. These
diagnostics do not account for drift across launches. Check the two
launch orders separately.

## Offline search control

The optional feedback replay uses trusted AxonMill example callbacks.
Use matching main and graph builder archives, a trusted [optimizer
executable](../builders/graph/README.md#独立优化器接口) and two standard
exports each for decoder and denoiser. Set OUT to
an empty directory. The installed builder needs Torch and ONNX on its
isolated Python path. Use the offline upgrade_torch tool for trusted
legacy captures before running either arm. The recorded run used this
migration for both Torch files and verified exact example output equality.

```sh
set -eu
suite=.github/scripts/smoke-graph-suite.sh
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$MODELS/ddpm-cifar10-32" > "$OUT/fixed.json"
"$suite" "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" "$MODELS/ddpm-cifar10-32" --feedback > "$OUT/adaptive.json"
"$OPTIMIZER" verify-v1 \
  "$OUT/adaptive.json" --control "$OUT/fixed.json"
```

Use OUT=replays/evidence/portable-optimizer with the same executable for the final check alone. Both trial
sets include the fixed plan. A smaller workspace can change scheduling
or throughput, so benchmark separately before promotion.

## Installed BF16 stage check

Set HOST to the unpacked binary, ARCHIVE to its original tar.gz, MODEL to the
checkpoint directory and PROFILE to the corresponding stock plugin.json.
Use a fresh OUT directory. Run from replays/benchmarks/native_stock in Bash
with each engine's dependencies available. Keep the GPU exclusive.

```bash
set -e
for ref in sglang vllm; do
  cap=6144
  if [[ $ref == vllm ]]; then cap=2304; fi
  dir="$OUT/$ref/$(basename "$MODEL")"
  mkdir -p "$dir"
  for tag in bf16 bf16-reverse; do
    engines=("$ref" muxrt)
    if [[ $tag == bf16-reverse ]]; then engines=(muxrt "$ref"); fi
    for engine in "${engines[@]}"; do
      opts=()
      case "$engine" in
        muxrt) opts=(--binary "$HOST") ;;
        sglang) opts=(--sglang) ;;
      esac
      python3 client_burst.py "$MODEL" "$dir/$tag-$engine.json" --isolate-first \
        --sequence-profile "$PROFILE" --width 4 --budget-mib "$cap" "${opts[@]}"
    done
  done
done
python3 check_bf16_release.py "$OUT" --seed 408024 --case "$MODEL" "$PROFILE" 6144 2304 \
  --archive "$ARCHIVE" --report "$OUT/summary.json"
```

The first-output proxy includes the first token. Decode starts once all
streams have emitted a token. Check both orders independently. Exit 1 with
a completed failing report means parity was missed. The report records the
archive digest and binds host and worker hashes to the stock descriptor
with four sessions. Calibrated deployments use the separate default check.
For replay, use the same archive and inputs with the saved json.gz tree.

## Calibrated archive stage check

Use the same conditions and variables as the installed BF16 stage check.
Keep the control (unmodified archive, no calibration) separate. For
a calibrated run use the stock descriptor, a new output and a separate
cache per reference. The following Bash example uses two profiles and
the existing 2% completion tolerance. For the earliest-first-output
objective set `policy=()` in both calibration and verification. The
reference environments must provide matching packages. Activate the
appropriate Python environment for each command.

```bash
set -e
policy=(--prefer-memory)
export MUXRT_LOCAL_STORAGE=reference
for ref in vllm sglang; do
  cap=2304
  if [[ $ref == sglang ]]; then cap=6144; fi
  dir="$OUT/$ref/$(basename "$MODEL")"
  mkdir -p "$dir"
  export MUXRT_CACHE="$dir/cache"
  python3 profile_layouts.py "$HOST" "$MODEL" "$PROFILE" "$cap" \
    --prepare-bundle "$dir/bundle" --completion-slack-pct 2 "${policy[@]}" > "$dir/calibration.json"
  for item in "bf16-$ref" bf16-muxrt bf16-reverse-muxrt "bf16-reverse-$ref"; do
    opts=()
    case "$item" in
      *-muxrt) opts=(--binary "$HOST" --calibrated-bundle "$dir/bundle") ;;
      *-sglang) opts=(--sglang) ;;
    esac
    python3 client_burst.py "$MODEL" "$dir/$item.json" --isolate-first --seed 408024 \
      --sequence-profile "$PROFILE" --width 4 --budget-mib "$cap" "${opts[@]}"
  done
done
python3 check_bf16_release.py "$OUT" --seed 408024 --case "$MODEL" "$PROFILE" 6144 2304 \
  --calibrated-archive "$ARCHIVE" "${policy[@]}" --report "$OUT/summary.json"
```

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
Provide a temporary filesystem large enough
for copies of the checkpoints. Use separate Python environments for media
(Pillow, NumPy, tokenizers, FFmpeg on PATH), vLLM and faster-whisper. Keep
the output directory separate from the temporary cache. Use a fresh
directory for each series. The runner rejects an existing environment,
raw records or summary. For large checkpoints put TMPDIR on a volume with
room for local copies and isolate the compiler caches for this run.

```sh
set -eu
mkdir "$OUT"
archive="$DIST/muxrt-$VERSION-linux-x86_64.tar.gz"
tests=replays/benchmarks/native_stock
.github/scripts/smoke-graph-suite.sh "$VERSION" "$DIST" "$OPTIMIZER" "$EXPORTS" \
    "$MODELS/ddpm-cifar10-32" > "$OUT/graph.json"
"$MEDIA_PY" "$tests/archive_suite.py" "$archive" "$OUT/graph.json" \
    "$MODELS" "$JFK" "$SD_REFERENCE" > "$OUT/media.json"
stage=$(mktemp -d)
trap 'rm -r -- "$stage"' EXIT
export TMPDIR="$stage" XDG_CACHE_HOME="$stage/cache" VLLM_CACHE_ROOT="$stage/vllm"
export TORCHINDUCTOR_CACHE_DIR="$stage/inductor" TRITON_CACHE_DIR="$stage/triton" CUDA_CACHE_PATH="$stage/cuda"
tar -C "$stage" -xzf "$archive"
binary="$stage/muxrt-$VERSION-linux-x86_64/bin/muxrt"
"$ASR_PY" "$tests/whisper_bench.py" "$binary" "$MODELS/whisper-tiny" \
    "$CT2_TINY" "$JFK" "$OUT/asr"
"$VLLM_PY" "$tests/qwen_bench.py" "$binary" "$MODELS/Qwen3-0.6B" "$OUT/text"
python3 -S "$tests/check_archive.py" "$OUT" --require-pass > "$OUT/resident.json"
```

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
