# Historical CUDA measurements on RTX 5060 Ti

The [current protocol](../../../docs/native-comparison.md) requires SGLang-Omni
and SGLang Diffusion. Neither was measured in this report.

Each cell lists MuxRT first, then its comparator. Cold time runs through
the first result. The last column uses the ratio of resident medians.
Links in the model column open individual pair records. Qwen3, Omni and
Whisper use the installed rc3 archive. SD timing uses the SD milestone.
All four have five alternating process pairs.

| Model | Comparator | Cold s | Resident ms | Units/s | Peak MiB | Latency reduction |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Qwen3-0.6B](qwen-math) | vLLM | 1.576 / 7.833 | 520.25 / 460.55 | 246.04 / 277.93 tokens | 2468 / 12510 | -12.96% |
| [Omni-3B](omni-rc3) | Transformers | 8.699 / 5.293 | 575.87 / 766.21 | 55.57 / 41.76 tokens | 9796 / 9714 | 24.84% |
| [SD 1.5](../sd15/pairs) | Diffusers | 5.388 / 4.189 | 3022.18 / 1287.86 | 0.331 / 0.776 images | 4162 / 3532 | -134.67% |
| [Whisper-tiny](whisper-rc3) | faster-whisper | 0.393 / 0.546 | 14.32 / 17.60 | 768.31 / 625.16 audio seconds | 576 / 300 | 18.63% |

The two latency wins are Omni and Whisper. Neither reduced peak memory.
Qwen3 used less memory and started faster but took longer per request.
SD 1.5 took 2.35 times as long as Diffusers. See the [image comparisons](../sd15/README.md)
and [speech setup](../whisper-tiny/README.md). The timed tasks use
128 Qwen3 tokens, 32 Omni tokens, one 20-step 512 × 512 image and an
11-second speech clip. Results cover these workloads only.

Both engines returned the five exact Qwen3 answers with arithmetic
reasoning enabled for the two calculations. In direct mode both scored
3/5 on the same questions and 2/5 on separate facts. Omni passed all
four media checks and Whisper had zero word errors. All three SD images
passed PSNR and SSIM thresholds. The source protocol predates timing.
The arithmetic mode was added after observing direct-answer failures.

Recompute scores and medians from the committed data without CUDA.

```sh
python3 replays/benchmarks/native_stock/check_pairs.py --historical
```

## Method and history


Use the [frozen protocol](../../../docs/native-comparison.md). Measurements
use the RTX 5060 Ti 16 GB, driver 595.112.07 and warm local files. Each
directory contains the environment with hashes, all five alternating pairs
and the aggregate medians. Cold time starts before process launch and
includes the native import, resolution and SDK startup. Native uses the
installed worker through the Rust stream example. Both test drivers include
tokenization and decoding. NVML samples compute processes in each group at
20 ms intervals, including allocations reserved by vLLM. These are sampled
peaks and may miss short spikes.

Use an external environment with vLLM 0.35.0, Torch 2.14.0, Transformers
5.25.1 and matching torchvision. The [checkpoint manifest](../stage-composition/omni/checkpoint.json)
and default Qwen3 recipe pin the original files. The tests use the same
[JFK WAV](../whisper-tiny/reference.json) as the speech comparison.

```sh
cargo build --locked --release -p muxrt --no-default-features --example stream_input
export TMPDIR=$HOME/.cache
tests=replays/benchmarks/native_stock
python3 "$tests/qwen_bench.py" ~/.local/bin/muxrt ~/models/Qwen3-0.6B /tmp/qwen-pairs
python3 "$tests/omni_bench.py" ~/.local/bin/muxrt ~/models/Qwen2.5-Omni-3B /path/to/jfk.wav /tmp/omni-pairs
```

## Qwen3-0.6B

In the [first series](qwen-pairs) both engines gave complete equations for
the two arithmetic questions. Both failed the number-only format gate. In
the [second series](qwen-final) the assistant prefix contains the expression
through the equals sign for those two questions on both engines. Only the
completion counts. This tests arithmetic completion and leaves unaided
format compliance unresolved. The other three questions, five expected
answers, strict normalization and timed workload are unchanged. To replay
the first series set `prefill = ""` in the quality loop.

The 0.2.0-multi archive gave 520.53 ms against vLLM at 458.02 ms, a
13.65% regression. Both passed all five short completions in each pair.
At batch one, vLLM had prefix caching disabled and a GPU allocation
fraction of 0.8. The measured difference in memory includes this reservation.
The timed prompt is 256 tokens with 128 new tokens and EOS ignored.

## Qwen2.5-Omni-3B

The [original 0.2.0-multi series](omni-pairs) gave 646.49 ms against
667.32 ms with Transformers SDPA, a 3.12% latency reduction. Both process
the same 112 × 112 red image and four seconds of PCM16, expand to 150
input tokens and generate 32 tokens with EOS ignored. Text after the first
EOS can diverge. Separate EOS-enabled calls check red, blue, transcription
and joint understanding. For WER, remove only the fixed introductory phrase
observed on the Transformers side and normalize punctuation and case.

The [0.2.0-rc1 series](omni-final) took 575.22 ms against 664.60 ms,
13.45% lower latency. Native won all five pairs. Peak memory increased by
82 MiB and launch through first output took 2.66 s longer. The worker
zero-pads the visual MLP width from 3420 to 3456 during load, uses BF16
projection inputs with FP32 accumulation for tiled prefill and schedules
neighboring token tiles against the same weight block. One warp normalizes
each encoder attention row. The dense text profiles retain two-term
activation splitting. There is no cross-request media cache.

All ten processes correctly named the red and blue images, transcribed
the six reference words and identified red and speech together. The new
native response says "a male speaking in English with a neutral mood".
The joint check accepts "speech" or "speaking". The fixture does not
evaluate mood. Transformers emitted token-range configuration warnings for
the unused audio output model. The benchmark loads the Thinker only.

## Shared service and local installation

The [mixed run](mixed.json) prewarms three workers in each deployment.
One combines Qwen3-0.6B and Whisper-tiny with SD 1.5, the other with Omni.
Both share one card. The service returns Paris and the full transcript on
each run. The SD image matches the isolated RGB digest after 20 denoising
steps. The other run reports audio, vision, prefill and text generation.
These tests exercise co-residency and scheduler steps. They do not claim
simultaneous execution of CUDA kernels or a mixed-workload speedup.

The [first file check](files-before-silence-fix.json) exposed the word
"you" on a one-second all-zero recording. The revised Whisper plugin
finishes after audio encoding for exactly zero PCM. This rule does not
filter low-level noise or other nonzero recordings.

For a local installation, build in the environment used for the native
archive with CUDA 13, Rust 1.95 and nlohmann JSON headers. Keep the
extracted plugins next to the executable. Choose an unused installation
directory and allow ample staging space on disk for model copies.

```sh
version=0.2.0-rc3
.github/scripts/package-release.sh "$version"
.github/scripts/smoke-release.sh "$version"
mkdir -p "$HOME/.local/share/muxrt"
tar -C "$HOME/.local/share/muxrt" -xzf "dist/muxrt-$version-linux-x86_64.tar.gz"
archive=$HOME/.local/share/muxrt/muxrt-$version-linux-x86_64
binary=$archive/bin/muxrt
export TMPDIR=$HOME/.cache
tests=replays/benchmarks/native_stock
wav=/path/to/jfk.wav
ref=/tmp/sd15-reference
python3 "$tests/file_inputs.py" "$binary" ~/models "$wav"
python3 "$tests/mixed_modal.py" "$binary" ~/models "$wav" "$ref"
python3 "$tests/shared.py" "$binary" ~/models replays/evidence/native-multi/*/a1.json.gz
python3 "$tests/modal.py" "$archive" ~/models/Qwen2.5-Omni-3B ~/models/ddpm-cifar10-32 "$wav"
python3 "$tests/sd15_quality.py" ~/models/stable-diffusion-v1-5 "$ref" /tmp/sd-check --muxrt "$binary"
```

Use the [SD reproduction steps](../sd15/README.md) to prepare the reference
directory first. The file test needs Pillow and FFmpeg. The controller uses
NumPy and tokenizers. The DDPM comparison also uses Torch and Diffusers
in the external environment.

The rc1 [text service](text.json) matched 3,072 isolated tokens across
48 requests with batch widths up to two for SmolLM2-135M-Instruct,
Qwen3-0.6B and Qwen3-4B. The [Omni and DDPM service](modal.json) passed
all seven jobs with a maximum RGB byte difference of one. Running the SD
quality probe and service on rc1 reproduced [the earlier report](../sd15/quality.json)
byte for byte. The rc1 archive SHA-256 was
`acdea5f31b66cf019fd6ffbf2963ec1a4dac932d05438c06e0bf2313be0d1996`.
The rc2 archive with the silent audio fix and CLI diagnostic cleanup has
SHA-256 `e73667e8f284ce480c77acae9ea900236964bc7e825054da7cf1b39a18f37dc2`.

## Additional checks in the installed candidate

The local `0.2.0-rc3` archive (native source at 072e9e83) has SHA-256
`5c61096053826789fb7d14e3e6fe2ed4415a484f2d9ff0b1c725bc2579e9adca`.
The smoke check verifies extraction, plugin removal, corrupt checkpoint
rejection and runtime dependencies. The package contains no model data.

The [additional unassisted Qwen panel](qwen-facts) at rc1 failed in both
engines. On each of the five runs both said Verona, Berlin, Mercury,
Au and O₂. The original ASCII-only scorer discarded the subscript on O₂,
which inflated the score to 3/5. Raw rows retain the original match flags.
The corrected scorer normalizes Unicode before token comparison and gives
2/5. The separate [all-thinking probe](all-thinking-probe.json) in the
native engine answered both arithmetic questions with the requested
numbers but missed Mars. The command below reruns the separate facts check
and is expected to return nonzero with this checkpoint.

```sh
python3 "$tests/qwen_bench.py" "$binary" ~/models/Qwen3-0.6B /tmp/qwen-facts --facts
```

The [rc2 speech comparison](whisper-rc2) passed transcription quality and
missed the speed gate at 16.87 vs 18.64 ms (9.49%). The rc3 worker
bulk-copies long printable ASCII strings into the parsed JSON command,
decodes complete Base64 groups together and transposes cross-attention
values once per recording. It still encodes every recording independently.
The [rc3 run](whisper-rc3) took 14.32 vs 17.60 ms (18.63% lower)
and won all five pairs. Both engines had zero WER in all ten processes.
Short runs vary, especially for faster-whisper. The only speed fixture
is the 11-second English JFK excerpt. See [conversion and execution
commands](../whisper-tiny/README.md). The [rc2 file test](files-rc2.json)
also shows the empty silent transcript and identical first and last outputs.

The C++ protocol check compares fast and standard parsing, including
duplicate keys, escaped values, malformed input and Base64 padding.

```sh
g++ -std=c++17 -Isrc/platform/native/include "$tests/command_json.cpp" -o /tmp/check-command
/tmp/check-command
```

The [rc3 file checks](files-rc3.json) were byte-identical to the rc2
report. The [rc3 shared sessions](mixed-rc3.json) verified all six replies
and reproduced the original first SD fixture. The full three-image SD
scores and timings above come from the SD milestone. Only the first
image was replayed in the rc3 mixed panel.

### Arithmetic without answer prefixes

The final Qwen3 test uses the original five questions and exact answers
from the first series. The benchmark enables Qwen's thinking mode for
the arithmetic subset, with the same mode in both engines. It scores the
final answer after the closing tag and fails a missing closing tag. No
expression or answer prefix is supplied. This setting was chosen after
the earlier format failures and frozen in da8bd082 before the new pairs.
The separate quality calls permit up to 896 tokens and have explicit stop
IDs. Arithmetic can use over 100 generated tokens for a one-digit result.
The 256 + 128 timed request is unchanged. This mode selection belongs to
the evaluation harness. The default CLI still uses direct answers.

```sh
python3 "$tests/qwen_bench.py" "$binary" ~/models/Qwen3-0.6B /tmp/qwen-math --reason-math
python3 "$tests/omni_bench.py" "$binary" ~/models/Qwen2.5-Omni-3B "$wav" /tmp/omni-rc3
```

In [the rc3 Omni run](omni-rc3), Transformers process medians ranged
from 671.66 to 884.37 ms. No pairs were excluded. Native varied from
574.10 to 576.38 ms. The larger advantage here compared with rc1 came
mostly from the slower comparator. At the earlier 664.60 ms baseline
the rc3 median would still be about 13% lower. The comparison does not
establish a further native speedup of that magnitude over rc1.
