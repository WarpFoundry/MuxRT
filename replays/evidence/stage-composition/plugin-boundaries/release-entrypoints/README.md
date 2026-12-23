# Release-local stage activation

The service and offline SDK loaded a two-stage sensor package. Both stages used a callable from the same release as the model. An optional provider raised on import and remained unselected throughout the successful run. Selecting a missing export failed at load. The test also covers mixing package-managed slots with resolved entrypoints. [Service and SDK regression](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/plugins/stage_entrypoints.py)

| Hardware and path | Outcome |
| --- | --- |
| RTX 5060 Ti, pretrained DDIM image denoiser | Four independent service starts used graph forward, prepared full step, prepared full step and graph forward in order. On each start all 38 solo images and both overlapping sessions matched the upstream image hashes. All four reserved 1,668 MiB on CUDA. A separate check compared every intermediate image for schedule lengths 1 through 50. All 1,275 steps matched. [Service receipts](diffusion.json.gz) · [State comparison](diffusion-states.json.gz) |
| RTX 5060 Ti, Qwen2.5-Omni-3B Thinker | The same worker bound the text attention implementation and four-token turn function while retaining its audio and vision forwards. Image, audio and joint inputs matched greedy reference output of 10, 18 and 11 tokens respectively. Image and audio sessions overlapped and each reproduced its reference. The CUDA grant was 11,968 MiB. [Bindings and matched requests](omni.json.gz) |
| Intel AI Boost, compiled DDIM fixture | The same three graphs ran under the built-in NPU queue and an externally registered queue. Both instances confirmed 367,476 backed bytes, reserved 145 MiB of shared host memory and returned identical latents. The device busy counter advanced in each run. This exercises compatibility with a package that binds its own stages. [Queue and memory receipts](npu.json.gz) |

For the image denoiser, the 32 distinct single-step requests ran twice per provider without tracing. Median client latency across 64 observations was 5.45 ms for the graph forward and 4.99 ms for the prepared full step. These timings compare two implementations with the new binding path. They do not isolate the cost of moving binding to a release-local factory. The [previous archive](../../image-diffusion/prepared/summary.json) reports the same workload by provider and run.

From the repository root, build the release executable and SDK example, then run:

```sh
cargo build --release -p muxrt --bin muxrt --example stream_input
python3 -m unittest tests.plugins.stage_entrypoints tests.plugins.task_runner
python3 -m replays.benchmarks.stage_composition.image_diffusion.replay \
  "$DDIM_CHECKPOINT" "$DDIM_PYTHON" target/release/muxrt diffusion.json \
  --short-panel --compare-to-graph cuda.ddim-time-table
"$DDIM_PYTHON" replays/benchmarks/stage_composition/image_diffusion/step_states.py \
  "$DDIM_CHECKPOINT" diffusion-states.json --provider cuda.ddim-time-table
MUXRT_COOPERATIVE_YIELD=1 python3 -m replays.benchmarks.stage_composition.omni.replay \
  "$OMNI_CHECKPOINT" "$OMNI_PYTHON" target/release/muxrt "$JFK_WAV" omni.json \
  --paired-repeats 4 --group-text --text-attention --step-slice-ms 42
python3 -m replays.plugins.npu_queue_class "$COMPILED_DDIM_FIXTURE" target/release/muxrt npu.json
```
