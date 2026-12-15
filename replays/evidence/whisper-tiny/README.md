# Whisper-tiny comparator

The fixed quality and timing clip is the 11-second English JFK WAV at
16 kHz, mono, PCM16. [Hashes and reference transcript](reference.json)
pin the recording, unmodified multilingual OpenAI Whisper-tiny weights
and FP16 CTranslate2 conversion. Faster-whisper 1.2.1 with CTranslate2
4.9.3 returned all 22 words on the RTX 5060 Ti. The measurement uses
beam one, temperature zero, English transcription, no timestamps or VAD.
This file describes the external comparator only.

In the external conversion environment with Transformers 5.26.0 and
CTranslate2, then the external benchmark environment with faster-whisper
and CUDA 12 BLAS libraries on its loader path, run

```sh
test=replays/benchmarks/native_stock/whisper_reference.py
python3 "$test" /tmp/ct2-tiny --convert ~/models/whisper-tiny
python3 "$test" /tmp/ct2-tiny --check /path/to/jfk.wav
```

## Native log-Mel comparison

The CUDA frontend consumes up to 30 seconds of mono PCM16, pads with
silence and uses the 80-band filter bank in the original checkpoint.
The [feature probe](features.json) compares 3,000 frames of FP16 input
to faster-whisper before either encoder runs. To reproduce with the same
clip and the external test environment

```sh
tests=replays/benchmarks/native_stock
nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 -Iextensions/whisper-cuda \
  "$tests/whisper_features.cu" -o /tmp/whisper-features
python3 "$tests/whisper_features.py" /tmp/whisper-features ~/models/whisper-tiny /path/to/jfk.wav
```

## Installed speech benchmark

The Linux 0.2.0-multi archive at 8bccb5e2 passed all five process pairs
on an RTX 5060 Ti 16 GiB. See [per-process results and hashes](pairs).
Each process transcribed the same 11 seconds after one launch request
and one extra warm-up, with three timed resident requests. All ten
processes returned the same 22 words after punctuation normalization,
including every repeated call. This verifies a single clean English clip.

| Engine | Cold s | Resident ms | Audio seconds/s | Peak MiB | WER |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native Whisper-tiny | 0.377 | 16.62 | 661.7 | 576 | 0 |
| faster-whisper | 0.592 | 21.11 | 521.0 | 300 | 0 |

The resident latency reduction was 21.3%. Peak compute memory was 276 MiB
higher. The [initial SDK experiment](initial-sdk/summary.json) had a 32.75 ms
median. That version used synchronized iostream reads and passed audio
through an extra JSON controller. The installed CLI accepts length-prefixed
PCM on standard input. Every measured request transfers PCM, encodes audio,
recomputes the decoder prefix and produces a complete host transcript.
The comparator starts with predecoded float samples in memory and consumes
the full generator. No output cache or time-dependent speech filtering is used.

Set the same library path as for the control check. Use the environment
with faster-whisper for both arms. The native program itself has no
Python or Torch dependency.

```sh
python3 replays/benchmarks/native_stock/whisper_bench.py \
  ~/.local/bin/muxrt ~/models/whisper-tiny /tmp/ct2-tiny /path/to/jfk.wav /tmp/asr-pairs
```
