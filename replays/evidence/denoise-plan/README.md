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

MuxRT 1e0b2405 and AxonMill e5527b6 used the same checkpoint and GPU as above. Follow the [dual import instructions](https://github.com/WarpFoundry/MuxRT/blob/3365993b4051b24c6792e4918c46a5f0e2b20b2e/builders/graph/README.md#ddpm-去噪图) to generate the current worker and [descriptor comparison](import.json). The two image hashes refer to seed 0 with one step, first with the original graph and then with the final normalization activation disabled. Both used the same binary. The replay also rejects a changed weight, unsupported convolution grouping, wrong descriptor version, self-reference, wrong projection input and unknown operator.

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

## Implicit convolution

MuxRT 2fcc8c3d and AxonMill a57f926. One RTX 5060 Ti, CUDA 13.0.88, the same FP32 safetensors and one worker binary across all variants. The [screen](screen.json) varies the minimum unfolded tensor size. Each worker stays warm in its own SDK process. Each round sends the same seed to each process serially in shuffled order. Timings cover JSONL write through response read, including the SDK, GPU synchronization and IPC. Loading, two warmup requests and output comparison are excluded. A mismatch aborts the replay.

| Minimum size | Implicit projections | Session MiB | 12-step median ms |
|---|---:|---:|---:|
| Baseline | 0 | 31 | 255.20 |
| 8 MiB | 4 | 14 | 244.33 |
| 4 MiB | 14 | 9 | 232.54 |
| 1 MiB | 27 | 7 | 218.54 |
| 0 | 52 | 7 | 195.91 |

The [holdout](holdout.json) uses 12 new seeds and 20 steps. The 52-projection variant reduced median request time from 424.05 to 325.18 ms. [Observed tensor lifetimes](implicit-memory.json) show 123,678,720 fewer bytes of cumulative temporary outputs per step and a reduction in peak live payload from 18,364,416 to 4,732,928 bytes. These are logical tensor sizes. The session allowance includes slot sizing and state. Neither number measures actual GPU traffic or process memory. The unmodified descriptor remains the default for other machines.

Use the installed host with its graph builder and DDPM plugin, absolute CHECKPOINT and EXPORTS paths, and AXONMILL pointing to the optimizer checkout. Keep the local host and SDK built as above for the probe harness. Generate every plan from the same base deployment. Import each plan through the installed host. The commands below replay the measured winner. On a new system check the selected digest before choosing the holdout package.

```sh
work=$(mktemp -d)
bench=replays/benchmarks/native_stock
evidence=replays/evidence/denoise-plan
host=target/release/muxrt
"$HOST" import "$CHECKPOINT" "$work/original" --graph "$EXPORTS/denoiser.onnx"
base="$work/original/package"
python3 "$bench/denoise_installed.py" "$HOST" "$work/original" --observations "$work/base.json" > "$work/images.json"
for mb in 0 1 4 8; do
  (cd "$AXONMILL" && python3 -m axonmill.compilers.denoiser_plan "$work/original" "$work/m$mb.json" \
    --observations "$work/base.json" --minimum-bytes "$((mb*1048576))")
  "$HOST" import "$CHECKPOINT" "$work/m$mb" --graph "$EXPORTS/denoiser.onnx" --plan "$work/m$mb.json"
  cmp "$base/worker" "$work/m$mb/package/worker"
done
python3 "$bench/denoise_variants.py" "$host" "$CHECKPOINT" "$base" "$work/m0/package" \
  "$work/m1/package" "$work/m4/package" "$work/m8/package" --rounds 10 --steps 12 > "$work/screen.json"
(cd "$AXONMILL" && python3 -m axonmill.compilers.select_variant "$work/screen.json")
sha256sum "$work"/m*/package/plugin.json
python3 "$bench/denoise_variants.py" "$host" "$CHECKPOINT" "$base" "$work/m0/package" \
  --rounds 12 --steps 20 --seed 3000 > "$work/holdout.json"
(cd "$AXONMILL" && python3 -m axonmill.compilers.select_variant "$work/screen.json" \
  --holdout "$work/holdout.json" --candidate "$work/m0/package/plugin.json")
python3 "$bench/denoise_plan.py" "$host" "$CHECKPOINT" "$base" "$work/m0/package" \
  --observations "$work/selected.json" > "$work/images.json"
cmp "$work/images.json" "$evidence/images.json"
python3 "$bench/denoise_latents.py" "$host" "$CHECKPOINT" "$PWD" "$PWD" \
  --candidate-descriptor "$work/m0/package/plugin.json" > "$work/latents.json"
cmp "$work/latents.json" "$evidence/latents.json"
for variant in base selected; do
  python3 -I "$AXONMILL/axonmill/compilers/phase_memory.py" "$work/$variant.json" > "$work/$variant-memory.json"
done
```

Deploy the selected imported package. Recollect observations whenever the worker or base descriptor changes. Logical indices refer to values in the normalized graph. Zero marks operations outside the imported graph.

## Two-source channel views

Generate a combined plan from the original deployment and trace. Both Torch and ONNX imports can consume the same choices. The native extension independently checks each reader and keeps both sources live through their last use. Unsupported consumers retain explicit copies.

```sh
(cd "$AXONMILL" && python3 -m axonmill.compilers.denoiser_plan "$work/original" "$work/views.json" \
  --observations "$work/base.json" --minimum-bytes 0 --channel-views)
"$HOST" import "$CHECKPOINT" "$work/joined" --graph "$EXPORTS/denoiser.pt2" --plan "$work/views.json"
python3 "$bench/denoise_plan.py" "$host" "$CHECKPOINT" "$work/m0/package" "$work/joined/package" \
  --observations "$work/joined.json" > "$work/view-images.json"
cmp "$work/view-images.json" "$evidence/images.json"
python3 "$bench/denoise_latents.py" "$host" "$CHECKPOINT" "$PWD" "$PWD" \
  --baseline-descriptor "$work/m0/package/plugin.json" --candidate-descriptor "$work/joined/package/plugin.json" > "$work/view-latents.json"
cmp "$work/view-latents.json" "$evidence/latents.json"
python3 -I "$AXONMILL/axonmill/compilers/phase_memory.py" "$work/joined.json" > "$work/joined-memory.json"
python3 "$bench/denoise_variants.py" "$host" "$CHECKPOINT" "$work/m0/package" "$work/joined/package" \
  --rounds 20 --steps 12 --seed 1000 > "$work/view-screen.json"
python3 "$bench/denoise_variants.py" "$host" "$CHECKPOINT" "$work/m0/package" "$work/joined/package" \
  --rounds 20 --steps 16 --seed 2000 > "$work/view-holdout.json"
python3 -I "$AXONMILL/axonmill/compilers/select_variant.py" "$work/view-screen.json" \
  --holdout "$work/view-holdout.json" --candidate "$work/joined/package/plugin.json"
```

The m0 package appears as base in the [screen](channel-view/screen.json) and [holdout](channel-view/holdout.json). Both used a single worker binary across variants. The separate latent comparison used an instrumented binary. The replay also changes one reader after another compatible reader and checks that native inspection refuses the invalid descriptor.
