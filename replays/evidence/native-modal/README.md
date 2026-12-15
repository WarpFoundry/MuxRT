# Native Omni and image diffusion

2026-12-15, RTX 5060 Ti 16 GiB, driver 595.112.07, Linux x86-64,
Rust 1.88 and CUDA 13. The local a8d883fb preview archive was 6,082,472
bytes excluding model files. Python is used for external comparisons only.

## Shared service

One invocation of the extracted binary prewarmed the two installed plugins
and processed seven requests. [Outputs, phases and versions](shared.json).

* [Qwen2.5-Omni-3B](../stage-composition/omni/checkpoint.json) read BF16
  Thinker tensors from original shards. Pure red and blue RGB frames were
  identified correctly. The first four seconds of the JFK fixture yielded
  “And so my fellow Americans, ask.” The surrounding text differed from
  the [historical Transformers replay](../stage-composition/omni/replay.json).
  The combined red-frame and audio reply described a red image and a speech.
  A separate CLI check with a blue frame and the same recording changed
  the color to blue. This is a small functional panel. It does not measure
  speech accuracy, visual reasoning or a speed advantage over Transformers.
* [Google DDPM CIFAR-10](../stage-composition/image-diffusion/checkpoint.json)
  ran an unconditional UNet with DDIM, eta zero. For each of 1, 8 and 50
  steps, the worker received the exact same FP32 initial noise as Diffusers
  0.43.0. All 3,072 RGB channels matched after one step. At 8 and 50 steps
  maximum absolute byte error was one and mean errors were 0.059 and 0.049.
  Each step returned to the scheduler. The native seed generator differs
  from torch. Pass explicit noise for comparisons.
* The deployment grants one active Omni request and two independent diffusion
  sessions. This verifies coexistence on the same device. Concurrent GPU
  kernel execution was not measured.

## Single-image timing

Three process pairs, native first, with cached local files and eight DDIM
steps on a common Gaussian sample. Native elapsed time includes import,
resolution and SDK launch. External elapsed time includes framework import
and pipeline construction. Both timers stop after receiving the RGB array.
Each process repeats five times. The table reports the median first call
and median of the three process-level warm medians. Native calls include
JSON transport. Diffusers runs in the controller process. Maximum RGB
byte difference was one in each pair. [Raw measurements](ddim.json).

| Mode | MuxRT | Diffusers |
|---|---:|---:|
| Startup through first image | 0.490 s | 2.337 s |
| Resident image | 173.71 ms | 39.42 ms |

Startup was faster for this workload. The native FP32 convolution path
still took about 4.4 times as long per resident image. This measurement
does not cover Stable Diffusion, FLUX or text-conditioned generation.

## Reproduction

Use the [archive instructions](../../../docs/first-chat.md) for the runtime
commands and media formats. The external harness needs PyTorch, Diffusers
and tokenizers. Run from the checkout, with APP pointing at the unpacked
archive, OMNI and DDPM pointing at the two original model directories,
and JFK pointing at the mono 16 kHz WAV fixture.

```sh
export MUXRT_CACHE=$(mktemp -d)
bench=replays/benchmarks/native_stock
cargo build --release --locked -p muxrt --no-default-features --example stream_input
python3 "$bench/modal.py" "$APP" "$OMNI" "$DDPM" "$JFK"
for i in 1 2 3; do
  for engine in native diffusers; do
    python3 "$bench/ddim.py" "$engine" "$APP" "$DDPM" > "$engine-$i.json"
  done
done
```
