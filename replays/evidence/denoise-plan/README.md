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
