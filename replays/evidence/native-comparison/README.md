# Installed Qwen and Thinker comparisons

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
