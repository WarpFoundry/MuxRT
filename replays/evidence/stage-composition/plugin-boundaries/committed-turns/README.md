# Sharing a turn provider across model stages

A model release selects the installed provider in its manifest and binds its own completed-step function at worker startup. The CUDA image package binds it to denoising. The Omni package binds it only to text decode. A compiled Intel NPU package binds it to denoising while retaining the resource reports required by its graphs. The stage name and maximum width belong to each package. The host continues to own fixed grants, deadlines and dispatch. [Package interface](../../../../../docs/model-packages.md#repeating-work-inside-one-dispatch) · [Provider implementation](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/src/platform/python/runtime/cooperation.py)

## CUDA image generation

Two control–candidate–candidate–control sequences used the same pretrained DDIM checkpoint, time-table CUDA graph, fixed grant and input panel. Each of the eight starts ran 38 distinct seed and schedule pairs. The control dispatched one step at a time. The candidate allowed up to four committed steps per dispatch. The table reports pooled client latency medians across four starts per configuration. The final column is the lowest per-start median across 68 earlier comparable starts with the same inputs, outputs, trace policy, runtime versions and grant. [Raw measurements](diffusion.json.gz) · [Quantiles and historical sources](summary.json)

| Noise steps | Requests per configuration | Single step | Bound turn | Previous best |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 132 | 4.74 ms | 4.61 ms | 4.45 ms |
| 8 | 4 | 32.82 ms | 30.68 ms | 32.66 ms |
| 12 | 12 | 50.96 ms | 46.22 ms | 48.83 ms |
| 50 | 4 | 208.88 ms | 190.82 ms | 201.19 ms |

All four candidate starts individually improved on the earlier 8-, 12- and 50-step medians. One-step P95 rose from 5.04 to 5.17 ms. The 50-step schedule used 13 dispatches. Images matched the independent Diffusers reference. The offline SDK reproduced the six frozen cases at each of four activations. A separate comparison covered schedule lengths 1 through 50, checking intermediate tensors against the direct control at all 540 returned boundaries across 1,275 noise steps. [State comparison](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/image_diffusion/step_states.py)

With streaming Whisper on the same GPU, each of four starts completed 48 images with 12 noise steps apiece and six speech chunks. Per-start elapsed time was 2.454 and 2.449 s for single steps, and 2.261 and 2.257 s for grouped steps. Dispatches fell from 576 to 152 per start. The slowest speech chunk across starts took 34.74 ms for single steps and 34.79 ms for grouped steps, within the 120 ms target. Image hashes, speech tokens and grants matched across the crossover. The trace records when the host published a yield hint and received the completion. It does not measure when the worker read the hint. [Crossover and per-request traces](diffusion.json.gz)

## Multimodal and NPU boundaries

The 3B Omni Thinker ran the same image, audio and combined inputs with release-local and installed turn providers alongside the same text-attention implementation. The generated sequences matched the greedy reference and archived outputs at 10, 18 and 11 tokens respectively. Overlapping image and audio requests also matched. This comparison establishes interchangeable implementations at one stage. [Omni bindings and paired timings](omni.json.gz)

On Intel NPU, the compiled package kept three graphs resident with a 145 MiB fixed grant in the shared host memory domain. Service and offline SDK returned the same latent and all three step-specific resource reports. A guided request paused after one step for new input and resumed successfully. Maximum absolute error against the CPU numerical reference was 0.000584 or less. Both paths advanced the hardware busy counter. [NPU trace and fixed grant](npu.json)

## Regression panels

Six language panels used their existing MTP, XPress and DSpark packages. All 388 requests matched the frozen token sequences. One of twelve decode and client rates reached its earlier high. Two four-model starts used the frozen generation, ASR, embedding and decision plans. All twelve speech requests met the 120 ms target. Pooled P95 was 33.23 ms for speech, 368.53 ms for generation, 13.42 ms for embedding and 13.77 ms for decision. The final start reached zero of five historical mixed-workload records. These panels check unchanged deployments alongside the optional plugin. [Language rates](language.json) · [Traces and executable receipts](language) · [Four-model runs](four-models.json.gz) · [Matched history](summary.json)

## Reproduction

Run from the repository with the release controller and the release SDK example built. Set `WORKER` to the Python executable with the model's device dependencies, `DDIM` and `OMNI` to the local checkpoints, `WHISPER` to the ASR release and `WAV` to the frozen speech input. Run GPU trials serially. For the NPU trial, use the worker environment with access to the device and set `COMPILED` to the directory containing the compiled graph artifacts.

```sh
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
bench=tests.benchmarks.stage_composition
service=target/release/muxrt
sdk=target/release/examples/stream_input
python -m "$bench.image_diffusion.replay" "$DDIM" "$WORKER" "$service" solo-1.json --bounded-turn --short-panel
python -m "$bench.image_diffusion.replay" "$DDIM" "$WORKER" "$service" solo-2.json --bounded-turn --short-panel --sdk "$sdk"
python -m "$bench.image_diffusion.audio" "$DDIM" "$WHISPER" "$WORKER" "$service" "$WAV" solo-1.json audio.json --bounded-turn
"$WORKER" -m "$bench.image_diffusion.step_states" "$DDIM" states.json --provider cuda.ddim-time-table --bounded-turn
for turn in group-text installed-turn; do
  python -m "$bench.omni.replay" "$OMNI" "$WORKER" "$service" "$WAV" "$turn.json" "--$turn" --text-attention --step-slice-ms 42 --paired-repeats 2
done
python -m "$bench.npu_committed_turn" "$COMPILED" npu.json
```
