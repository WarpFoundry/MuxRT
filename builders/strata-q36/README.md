# strata-q36 step program builder

This builder turns Strata's hand-written Qwen3.6-35B-A3B q36 engine into a MuxRT step program: `libq36_step.so` (C ABI 1, `src/platform/native/include/muxrt/step_abi.h`) and its `program.json` (format `muxrt.step.cuda-so`). It runs outside MuxRT. The engine only validates, loads, executes and schedules the result through `src/plugins/devices/cuda/native/step_so_worker.cpp`. Strata is the comparison baseline for E1. Nothing from it is linked into MuxRT itself.

## Build

```sh
STRATA_SRC=/path/to/Strata \
STRATA_BUILD=/path/to/strata-build-pic \
CUDA_HOME=/usr/local/cuda \
OUT=/path/to/out \
builders/strata-q36/build.sh
```

- `STRATA_BUILD` is a CMake build of `$STRATA_SRC/engine` configured with `-DCMAKE_POSITION_INDEPENDENT_CODE=ON`. Its static libraries are linked into the shared object.
- `CUDA_ARCH` defaults to the compute capability of the first visible GPU. Set it to build for another target. The manifest records the result as `target.arch`.
- `manifest.py` records the library digest, the Strata version and git revision (with `-dirty` when the checkout has local changes), the source digest of `q36_step.cu`, `exports.map` and `q36_engine.cu`, and the model it was built for. The default model is `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (bytes and SHA-256). Use `--model-bytes` and `--model-sha256` for another file. Use `--ctx` and `--chunk` to change the context and prefill chunk options passed to the engine.

The published E1 run used Strata 0.1.62 (revision `58ee3227720629ff2e41d640165ebe89c880dfef`), CUDA 13 and `sm_120`.

## How the engine is adapted

- **Unchanged engine source.** `q36_step.cu` includes `q36_engine.cu` without modifying it.
- **Fatal paths throw.** The engine's fatal paths call `exit()`. The builder redefines `exit` to throw, and every ABI entry point turns the exception into an error message. If `create` fails, the partially built engine is not torn down: its device blocks live in the grant and are freed when the worker process exits. A failed load therefore costs one worker process, not a leak in a long-lived one.
- **Allocations go through the grant.** The link step wraps `cudaMalloc`, `cudaFree` and `cudaMemGetInfo` (`--wrap`), so every device allocation by the engine and Strata's static libraries comes from the worker's fixed grant. Free-memory queries report what is left of the grant. cuBLAS's internal workspace stays outside the pool and is declared through `outside_pool_mib`.
- **Expert placement follows the grant.** The engine places as many MoE experts on the GPU as free memory allows. Inside MuxRT, free memory is the grant, so the deployment's peak decides the placement. On the RTX 5060 Ti 16 GiB, a 15330 MiB peak places 70 of 256 experts per layer, the same as standalone Strata, and the logits are bit-identical. A 15360 MiB peak places 71, which changes the floating-point summation order: the logits differ slightly but the top-1 token is unchanged. See `replays/evidence/strata-q36`.

## Host requirements

The CPU expert pool pins about 19 GiB of host memory (18.75 GiB for the default model and placement) for as long as the program is loaded. Loading takes about 37 s from the page cache. Run one such model process at a time, and check that enough free RAM is available beforehand, because pinned pages cannot be swapped.

The program holds one sequence. A second concurrent request is refused at open. Each new request starts from a reset recurrent state, but the engine's hybrid expert cache keeps adapting its GPU expert slots across requests, as it does in standalone Strata. A request after another one can therefore differ from the same request in a fresh process in summation order, though not in its tokens in the published run. See `replays/evidence/strata-q36`. The buckets are `[1, 4096]`. Prefill runs as a single step per request, so a long prompt is not split by the scheduler's `budget_ms`.
