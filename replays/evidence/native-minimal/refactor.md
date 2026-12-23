# Lightweight runtime qualification

On 2026-12-14 the RTX 5060 Ti ran the following checks on the implementation through `b1e94976`. The [five acceptance criteria](../../../docs/development-plan.md#轻量运行时与模块边界验收) cover modularity and deployment. The timings below come from one mixed replay and do not establish a throughput improvement.

| Criterion | Observation |
|---|---|
| Standalone SDK | The no-default-features library built without dispatch, instance-batch or the Intel feature in its normal dependency tree. |
| Native CUDA | Both the SDK and service resolved a local projection package with Python execution denied. [Install sizes, memory and cold timing comparison](README.md) refer to the earlier loader revisions identified there. Both bindings passed the isolation check again after the remaining changes. |
| Optional plugins | Removing the speculative provider from the product manifest blocked a dependent release before activation. The existing worker continued ordinary generation. |
| Operator replacement | Switching the declared projection provider from GEMV to one-column GEMM preserved the grant and exact output. The worker confirmed the binding. |
| Ownership | Layer checks and regressions covered duplicate cancellation, failed loads, worker replacement and stale receipts. A retired worker cannot change the current grant. |

The native eight-token example exercises the optional generation runner, transactional KV pages and causal CUDA attention. SDK and service tokens matched a dense reference. The separate grouped-query kernel test measured maximum absolute error 1.38e-7 or less against FP64. These checks cover a small model. The four-model and diffusion replays below use Python workers.

## Single-device compatibility

After running each request alone, the harness submitted the three foreground jobs 100 ms after Qwen started. All four outputs matched isolated execution and passed the [reference checks](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/tests/harness/four_gpu_tasks.py). Every foreground turn fell inside the Qwen turn range.

| Model | First turn | Last turn | Elapsed ms |
|---|---:|---:|---:|
| Qwen3.5-0.8B | 84 | 166 | 4598.92 |
| BGE-small-zh-v1.5 | 91 | 91 | 100.02 |
| Kev-0.8b | 92 | 93 | 132.37 |
| Whisper-tiny | 94 | 118 | 192.17 |

One [latent denoiser trial](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/replays/benchmarks/stage_composition/diffusion_batches.py) matched all 160 measured outputs against eight serial inputs. Widths 1 through 4 accounted for 174, 8, 14 and 62 dispatches respectively. The same resident plan retained its 768 MiB host and 420 MiB GPU reservation.

## Reproduction

Run from the repository root with CUDA, C++ headers, Rust and the model worker environment available. The full workspace passed 349 Rust tests and 89 Python tests. The optional deepspec reference and ONNX NPU handoff skipped due to missing dependencies.

```sh
cargo build --locked -p muxrt --no-default-features --lib
cargo tree --locked -p muxrt --no-default-features -e normal
cargo build --locked --workspace --all-targets
cargo test --locked --workspace
python3 -m tests -j 4
cargo build --locked --release -p muxrt --bin muxrt
cargo build --locked --release -p muxrt --no-default-features --example stream_input
python3 -m tests --profile release tests.runtime.instance_isolation tests.plugins.trimmed_composition \
  tests.plugins.native_cuda_generation tests.plugins.native_paged_attention tests.runtime.native_local tests.scheduler.batch_work
```

Set MODEL_PACKAGES to muxrt-model-packages revision `f5d140df11336179ea15866c995d6c68d37748fd`, MODELS to the checkpoint root, KEV to the [pinned adapter directory](https://huggingface.co/jaredpalmer/kev-0.8b/tree/bf75a6a8848ea6960ff2ed108d9ed44c2941174f), BASES to the parent of Qwen3.5-0.8B-Base and WAV to the matching JFK recording. Activate the worker environment first.

```sh
export MUXRT_CATALOG_ADAPTERS="$MODEL_PACKAGES/encoders/adapter.py:$MODEL_PACKAGES/qwen/adapter.py"
export HF_HUB_OFFLINE=1
out=$(mktemp -d)
python3 src/products/muxrt/tools/catalog.py "$MODELS/whisper-tiny" "$MODELS/bge-small-zh-v1.5" \
  "$KEV" "$MODELS/Qwen3.5-0.8B" --bases "$BASES" --gpu-only --chunk 12 \
  --python "$(command -v python3)" > "$out/catalog.json"
python3 -m replays.integration.four_gpu_tasks "$out/catalog.json" "$WAV" "$out/four.json"
python3 -m replays.benchmarks.stage_composition.diffusion_batches target/release/muxrt \
  target/release/muxrt "$(command -v python3)" "$out/diffusion.json"
```

The diffusion command runs the same release in both slots for four consistency trials. Counts above describe one call to the trial function.
