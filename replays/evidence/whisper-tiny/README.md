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
