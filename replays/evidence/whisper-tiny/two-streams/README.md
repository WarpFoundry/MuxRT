# Whisper-tiny paired transcription

The native service runs one encoder at a time. Two recordings can keep
independent self-attention and cross-attention caches in the fixed pool.
Only matching decoder positions can share a turn. A single recording
uses its own slot when its peer ends. The first-step limit is 1 and the
resume width is 2. The declared GPU resident budget changed from 576 to
587 MiB. A model instance owns one CUDA graph per single slot and one
for a pair. All read the current input IDs and prefix length on device.

An unbudgeted turn advances at most four greedy decisions. It ends as
soon as either row finishes. With a step budget, each turn advances by
one decision. A decision includes EOS when present. Request outputs
exclude EOS. Cancellation takes effect between turns.

## Protocol

Use the [original WAV and FP16 conversion](../README.md) and the original
multilingual OpenAI Whisper-tiny checkpoint. English transcription uses
greedy decoding without timestamps or VAD. The full recording has a
22-word reference. The second input is its first five seconds. This is
one recording and its crops, insufficient to estimate corpus-wide WER.

The [driver](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/check_speech_pairs.py) rotates
service order over three fresh starts each on the same RTX 5060 Ti.
The [client](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/native_stock/speech_pairs.py) times from
host PCM through decoded text. MuxRT includes Base64, JSON, local pipes
and tokenization. Faster-whisper uses the direct Python API with two
threads and two CTranslate2 workers. The external checkpoint conversion
is pinned by SHA-256. The service paths have different transport costs.

The solo workload uses the full clip. The paired workload alternates
submission order. Each starts with five warmups followed by 64 timed
submissions. All times below are medians in milliseconds. The engine
summary is the median of three process medians. The checker compares
all native output IDs to the original single-session worker on the full
clip, three crops and digital silence. It also checks task-level WER on
the full recording and collects actual per-turn widths. The native
probe covers backfill, malformed input, slot reuse and a 5 ms step budget.

## Reproduction

Use a native Python environment with tokenizers, plus the separate
faster-whisper environment described in the parent directory.
Run from the repository root with the previous opening-preview CLI,
the new speech-window-preview CLI and a writable new output directory.

```sh
T=replays/benchmarks/native_stock
python "$T/check_speech_pairs.py" "$OUT" --previous "$OLD" --current "$CLI" \
  --external-python "$ASR_PYTHON" --external "$CT2_TINY" \
  --model ~/models/whisper-tiny --wav "$JFK_WAV"
python "$T/check_speech_pairs.py" replays/evidence/whisper-tiny/two-streams/window
```

## Exploratory controls

Before grouping unbudgeted decoder work, the paired implementation
returned control every token. In the [default CPU placement](single-turn)
runs its median paired time was 27.907 ms versus 27.903 for the previous
package and 23.362 for faster-whisper. Restricting every process to CPU
cores 0–7 with taskset gave [different timings](performance-cores) of
24.430, 30.563 and 22.380 ms respectively. The final measurements below
use the system default placement. CPU placement is unchanged by MuxRT.

## Packaged results

| Start | Previous solo | New solo | External solo | Previous pair | New pair | External pair |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 18.553 | 16.967 | 22.903 | 27.040 | 22.493 | 24.983 |
| 2 | 19.232 | 17.447 | 22.696 | 31.726 | 23.950 | 23.171 |
| 3 | 20.902 | 17.606 | 22.987 | 34.372 | 24.538 | 23.712 |
| Median | 19.232 | 17.447 | 22.903 | 31.726 | 23.950 | 23.712 |

Across the [recorded starts](window), solo and pair elapsed times
fell 9.3% and 24.5% versus the previous native worker. The new worker
beat faster-whisper on the single clip in all starts, and on the pair
only in start 1. Paired elapsed time was 1.0% higher in the median.
The higher variance on the native path warrants further profiling.

All original native IDs matched, including the 23 full-clip tokens.
Full-clip normalized WER was zero in all services. The cropped text
differs in punctuation and casing between implementations and has no
separate reference. With no budget the pair shared three turns and
the longer recording finished in four additional turns. The 5 ms
budget test took 10 and 24 individual decisions respectively.
