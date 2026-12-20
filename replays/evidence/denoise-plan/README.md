# DDPM execution plan parity

The old and new workers used the same local DDPM CIFAR-10 32 checkpoint with FP32 weights. The SHA-256 of diffusion_pytorch_model.safetensors was 1558dbe3fb093b0857d473e376b711eeda1b186c557be5e85b3a56300cd49f0f. Both workers were built with CUDA 13.0.88 and ran on an RTX 5060 Ti. The original worker came from 1a01f242. The planned worker uses a fused update operator, a device-local latent tensor and the platform cursor.

[Output hashes](images.json) cover 5 requests and 23 denoising steps on each path. The replay checked the full final RGB bytes across both workers, using both the SDK and the shared scheduler. It also checked the phase sequence, service work counts and repeated seed. It did not compare intermediate floating-point tensors, benchmark image quality or time another inference engine.

To reproduce from the repository root with CUDA_HOME set and a local checkpoint directory in CHECKPOINT, build both workers with their matching headers.

```sh
cargo build --locked --release -p muxrt --bin muxrt --example stream_input
work=$(mktemp -d)
git archive 1a01f242 extensions/ddpm-cuda src/platform/native/include src/plugins/devices/cuda/native/include | tar -x -C "$work"
(cd "$work" && sh extensions/ddpm-cuda/build.sh "$work/old")
sh extensions/ddpm-cuda/build.sh "$work/new"
python3 replays/benchmarks/native_stock/denoise_plan.py target/release/muxrt "$CHECKPOINT" "$work/old/ddpm" "$work/new/ddpm"
```

The test rebuilds manifests using each worker's inspector. An installed old package keeps its own binary and manifest. Repackage the new binary with its new execution plan and session budget together.

## Operator-level migration

The preceding single-update plan is the historical baseline. Version
9b2f3fb9 emits 240 physical nodes and uses the shared tensor planner. Its
[observations](tensors.json) cover one iteration, checked against another
iteration with the same shapes. The [offline estimate](pressure.json)
comes from AxonMill b90a52f. The [latent hashes](latents.json) are grouped
by SDK request, then step. Each digest covers 3072 little-endian FP32 values
before the next step or RGB conversion.

Run from MuxRT with CHECKPOINT, CUDA_HOME, CPATH and AXONMILL set. Use
the same build of the host and SDK example for both workers. The baseline
here already uses execution_plan and differs from the older control above.

```sh
work=$(mktemp -d)
mkdir "$work/base"
git archive fd465265 extensions/ddpm-cuda src/platform/native/include src/plugins/devices/cuda/native/include | tar -x -C "$work/base"
(cd "$work/base" && sh extensions/ddpm-cuda/build.sh "$work/old")
sh extensions/ddpm-cuda/build.sh "$work/new"
python3 replays/benchmarks/native_stock/denoise_plan.py target/release/muxrt "$CHECKPOINT" "$work/old/ddpm" "$work/new/ddpm" --observations "$work/tensors.json" > "$work/images.json"
cmp "$work/images.json" replays/evidence/denoise-plan/images.json
python3 replays/benchmarks/native_stock/denoise_latents.py target/release/muxrt "$CHECKPOINT" "$work/base" "$PWD" > "$work/latents.json"
cmp "$work/latents.json" replays/evidence/denoise-plan/latents.json
python3 -I "$AXONMILL/axonmill/compilers/phase_memory.py" "$work/tensors.json" > "$work/pressure.json"
cmp "$work/pressure.json" replays/evidence/denoise-plan/pressure.json
```

The latent test builds temporary copies with a pre-commit download hook.
It compares ordered SDK tensors between versions. Within each build it
also compares all service position and tensor pairs against the SDK as a
multiset, allowing interleaving. The service trace does not associate a
latent with a request ID. The uninstrumented replay compares final images
by request and rejects swapped sampler inputs and insufficient memory.
No instrumented binary is deployed. These checks establish parity with
the previous FP32 implementation only. They do not qualify throughput,
model quality or automatic frontend coverage.

## Imported denoiser

MuxRT 1e0b2405 and AxonMill e5527b6 used the same checkpoint and GPU as above. Follow the [dual import instructions](../../../builders/graph/README.md#ddpm-去噪图) to generate the current worker and [descriptor comparison](import.json). The two image hashes refer to seed 0 with one step, first with the original graph and then with the final normalization activation disabled. Both used the same binary. The replay also rejects a changed weight, unsupported convolution grouping, wrong descriptor version, self-reference, wrong projection input and unknown operator.

Compare with the last handwritten topology in the same shell.

```sh
mkdir -p "$work/before"
git archive 31af52dc extensions/ddpm-cuda src/platform/native/include src/plugins/devices/cuda/native/include | tar -x -C "$work/before"
(cd "$work/before" && sh extensions/ddpm-cuda/build.sh "$work/old")
python3 replays/benchmarks/native_stock/denoise_plan.py target/release/muxrt "$CHECKPOINT" \
  "$work/old/ddpm" "$work/current/ddpm" --observations "$work/observed.json" > "$work/images.json"
python3 replays/benchmarks/native_stock/denoise_latents.py target/release/muxrt "$CHECKPOINT" \
  "$work/before" "$PWD" > "$work/latents.json"
cmp "$work/images.json" replays/evidence/denoise-plan/images.json
cmp "$work/latents.json" replays/evidence/denoise-plan/latents.json
```

The imported graph schedules the first image projection before the time projections. Its intermediate identifiers can differ from the previous observation file. The 31 MiB session allowance, 240 physical nodes and 18,364,416 byte peak live payload remained unchanged.
