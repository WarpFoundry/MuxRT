# Binding a complete DDIM step at load

This optional qualification package extends the pretrained CIFAR-10 test. A model can expose its complete denoising update as a stage, including package-specific arithmetic. The scheduler sees one completed noise step and the number left. Each worker owns its CUDA graph. Each session owns its current image, which it updates before yielding. The time table contains only timesteps reachable under the 1–50-step limit. It stores positional time conditioning for this unconditional FP32 UNet. These results apply to this checkpoint, device and precision.

Two independent sessions alternated at every step for each complementary pair of schedule lengths. The original scheduler and the prepared package agreed exactly on all 1,275 intermediate tensors, progress reports and final checksums. The complete MuxRT socket requests also matched the standalone Diffusers pixel hashes, including 32 extra single-step seeds. Fixed reservations remained 1,668 MiB GPU and 2,048 MiB host. The compact time table and captured update together raised measured in-pool use by 6.35 MiB.

| Warm one-step requests | Direct pipeline median / P95, ms | Prior MuxRT graph median / P95, ms | Prepared MuxRT median / P95, ms |
| --- | ---: | ---: | ---: |
| Crossover 1 | 5.19 / 5.30 | 5.68 / 6.32 | 5.26 / 5.73 |
| Crossover 2 | 5.17 / 5.23 | 5.84 / 6.22 | 5.01 / 5.73 |

Each crossover used the same 32 distinct seeds, one direct measurement per seed and two per MuxRT provider. The service ran in control/candidate/candidate/control order with tracing disabled on these requests. The second crossover recorded demand-load plus first request at 2.78–2.79 s for the control and 3.09–3.11 s for the candidate. These first requests use 12 denoising steps. In the separate instrumented panel, the median 50-step request fell from 223.02 to 211.27 ms. In concurrent speech and image inference, each of two candidate starts completed 48 twelve-step samples in 2.526–2.536 s compared with 2.642–2.674 s for the two controls. All four reproduced the same image and transcription.

Precomputing the DDIM coefficients alone reduced median session initialization from 500 to 20 microseconds in a separate crossover. Its solo end-to-end latencies increased at all four sampled lengths. Precomputing the UNet's residual-block time projections supplied the larger end-to-end gain. Preserve the prior graph choice for services that prioritize cold start.

The [raw runs](trials.json.gz), [coefficient-only ablation](full-step-ablation.json.gz) and [summary](summary.json) include per-start measurements. Run the parent directory's replay and audio commands with `--compare-to-graph cuda.ddim-time-table`. Add `--short-panel` to the image replay for the two single-step comparisons. Use the package worker environment for the intermediate-state audit.

```sh
"$WORKER_PYTHON" replays/benchmarks/stage_composition/image_diffusion/step_states.py \
  "$CHECKPOINT" "$OUTPUT" --provider cuda.ddim-time-table
python3 -m replays.benchmarks.stage_composition.image_diffusion.report
```
