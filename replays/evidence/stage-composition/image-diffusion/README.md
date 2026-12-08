# A pretrained image denoiser on a shared GPU

The qualification package runs the float32 UNet from the public [Google CIFAR-10 checkpoint](https://huggingface.co/google/ddpm-cifar10-32/tree/267b167dc01f0e4e61923ea244e8b988f84deb80) with deterministic DDIM sampling. It loads only the UNet and scheduler configurations and the verified safetensors file. Each session owns its schedule and image. Each scheduler grant advances one denoising step. The optional forward binds a worker-local CUDA graph for the UNet. A session consumes the noise prediction and commits its next image on the device before returning control. The core scheduler has no image-specific logic.

A direct Diffusers 0.35.2 DDIMPipeline produced references for six seed/schedule combinations on an RTX 5060 Ti. The benchmark hashes all 3,072 float32 pixel values per generated image before conversion to 8-bit pixels. Six independent service starts ran the whole package, a bound eager forward and a bound captured forward in counterbalanced order. All 36 solo outputs and all 12 overlapping outputs matched their standalone reference. The overlapping sessions used different step counts and seeds. Their dispatch intervals overlapped in every start. Each instance reported 1,668 MiB device and 2,048 MiB host grants. [Checkpoint integrity](checkpoint.json) · [Per-step traces, standalone outputs and fixed-pool receipts](solo.json.gz)

| Denoising steps | Direct Diffusers, ms | MuxRT whole, ms | MuxRT bound eager, ms | MuxRT bound graph, ms |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 5.19 | 7.47 | 7.38 | 6.38 |
| 8 | 36.15 | 46.37 | 45.80 | 35.96 |
| 12 | 53.75 | 67.98 | 67.66 | 53.33 |
| 50 | 220.79 | 277.26 | 276.03 | 214.66 |

Direct times span a warm local pipeline call. Service times span socket request through delivery of the checksum. Values are medians across matching cases. Twelve steps used three distinct seeds, and each other length used one. Direct ran once after warmup and each service arm ran twice after warmup. The one-step case retains measurable service overhead. These samples do not establish a population latency percentile or image quality across a corpus.

## Concurrent audio

A second crossover kept the staged Whisper worker, the audio input and both fixed grants identical. It submitted eight 12-step image requests per audio boundary, 48 images and 576 UNet evaluations per start. Every image reproduced the direct reference hash. Every transcript matched its controls. Nine denoising steps started during the active speech stream in each of the four starts. [Mixed traces, physical grants and per-boundary times](mixed.json.gz)

| Image forward | Mixed run wall time, s | Median denoising dispatch, ms | Final audio response, ms |
| --- | ---: | ---: | ---: |
| Bound eager | 3.325 / 3.315 | 5.51 / 5.49 | 55.38 / 54.19 |
| Bound graph | 2.642 / 2.650 | 4.34 / 4.34 | 53.93 / 52.96 |

Run the modules below from the repository root with an executable test Python environment containing PyTorch, Diffusers, safetensors, Pillow and the Whisper package's dependencies. The optional worker receives an offline checkpoint directory containing the three manifest files. The benchmark assembles releases using hard links on the checkpoint filesystem. Use the waveform-graph Whisper package with a four-token turn and turn-level reporting for the mixed comparison.

```sh
python3 -m replays.benchmarks.stage_composition.image_diffusion.replay \
  "$CHECKPOINT" "$WORKER_PYTHON" "$MUXRT_SERVICE" "$SOLO_OUTPUT"
python3 -m replays.benchmarks.stage_composition.image_diffusion.audio \
  "$CHECKPOINT" "$WHISPER_PACKAGE" "$WORKER_PYTHON" "$MUXRT_SERVICE" \
  "$JFK_WAV" "$SOLO_OUTPUT" "$MIXED_OUTPUT"
```
