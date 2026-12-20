# SD 1.5 CUDA components

The removable text-to-image worker serves a single active session. It yields
after conditioning, after each UNet update and after VAE decoding. The worker
owns FP16 parameters and a reusable activation arena inside its fixed CUDA
grant. During inspection a shape-only pass uses the same first-fit allocator
and reference lifetimes as execution, including attention scores, convolution
scratch, skip tensors and both decoder paths. The highest address touched
determines the arena size, rounded up to 32 MiB with one extra granule
within a 1536 MiB ceiling. See [CLI usage](../../docs/first-chat.md).

The platform's FixedWorkspace borrows the backing grant. Its first-fit
inspection and the graph executor's best-fit allocations share BufferRanges
for 256-byte rounding, splitting and coalescing. The worker controls the
budget and orders reuse on its CUDA stream. The [migration check](../../replays/evidence/sd15/workspace.json)
covers both scheduling modes.

Use the original Diffusers directory layout from
`stable-diffusion-v1-5/stable-diffusion-v1-5` at
`451f4fe16113bff5a5d2269ed5ad43b0592e9a14`. Keep the model index,
tokenizer, scheduler and component configs. The three FP16 parameters
have the following SHA-256 digests.

```
77795e2023adcf39bc29a884661950380bd093cf0750a966d473d1718dc9ef4e  text_encoder/model.fp16.safetensors
c83908253f9a64d08c25fc90874c9c8aef9a329ce1ca5fb909d73b0c83d1ea21  unet/diffusion_pytorch_model.fp16.safetensors
4fbcf0ebe55a0984f5a5e00d8c4521d52359af7229bb4d81890039d2aa16dd7c  vae/diffusion_pytorch_model.fp16.safetensors
```

The encoder takes two sequences of 77 IDs. It writes the empty prompt
followed by the positive prompt as two contiguous 77 × 768 FP16 matrices.
The calling instance supplies its allocator. Only the standalone test
allocates directly. Input text should already be normalized UTF-8.
The tokenizer does not repair mojibake or expand HTML entities.

From the repository root with a CUDA compiler, nlohmann JSON headers and
an external test environment containing Transformers, Diffusers and Torch

```sh
model=$HOME/models/stable-diffusion-v1-5
tests=replays/benchmarks/native_stock
python3 "$tests/sd15_conditioning.py" "$model"
nvcc -std=c++17 -arch=compute_80 -code=compute_80 -O3 -Iextensions/sd15-cuda \
  "$tests/sd15_clip.cu" -o /tmp/sd15-clip
python3 "$tests/sd15_clip.py" "$model" /tmp/sd15-clip
```

On an RTX 5060 Ti the seven token sequences matched exactly. Both DDIM
coefficients matched within 5e-6 at each of 20 steps. With the three
prompts in the test, minimum context cosine similarity was 0.9999955 and
maximum mean absolute error per pair was 0.000984. These checks do not
establish output image quality or end-to-end performance.

Generate the external quality reference with
`python3 "$tests/sd15_reference.py" "$model" /tmp/sd15-reference`.
The [fixture manifest](../../replays/evidence/sd15/fixtures.json) pins
three prompts and seeds, initial latents, first and final scheduler outputs
and the SHA-256 of decoded RGB bytes. The callback runs only in this
quality probe and must be omitted from performance measurements.

For native image verification, use the same variables and reference directory
as above. The check requires NumPy and Pillow.

```sh
nvcc -std=c++17 -arch=compute_80 -code=compute_80 -O3 -Iextensions/sd15-cuda \
  -Isrc/platform/native/include "$tests/sd15_image.cu" -o /tmp/sd15-image
python3 "$tests/sd15_quality.py" "$model" /tmp/sd15-reference /tmp/sd15-native \
  --probe /tmp/sd15-image --muxrt "$HOME/.local/bin/muxrt"
```

The probe returns intermediate latents at steps 1 and 20. The service
must match its decoded RGB bytes and yield exactly 22 phases. The RGB SSIM
implementation uses an 11 × 11 Gaussian window with sigma 1.5, population
covariance and a valid region averaged over channels.

## Cooperative background images

For the service task `text-to-image`, add `"cooperative": true` to the input
to let the scheduler switch requests inside the UNet and decoder. The
single image session owns the time embedding, skip stack, current activation
and block cursor. Each yield synchronizes its stream. Closing the session
releases those activation slices back to the same fixed arena.

An update has 20 intermediate `unet_block` boundaries followed by one
`denoise` that commits the latent. The decoder reports 13 `vae_block`
boundaries followed by `decode_image`. The default remains one turn per
denoising step and one decoder turn. Fine-grained turns add synchronization
and IPC cost. They do not impose a hard deadline on individual CUDA kernels.

With `cooperative: true`, set `slice_ms` to a positive value up to 100 to
group consecutive blocks. After each synchronized block the worker checks
the smaller of this target and any host step budget. It returns after at
least one block, always before the latent update and final image. The
reported block count covers the work completed in that turn. Omit the
target or use zero for one block per turn. A single block can exceed the
target. See the four-model replay for a 50 ms example.

### Exact latent regression across CUDA implementations

Compile the current sd15_image.cu probe twice using the same compiler flags.
Point the extension include directory at each source tree in turn. Use
the current probe for both runs because older probes only emit two steps.

```sh
tests=replays/benchmarks/native_stock
for version in baseline candidate; do
  tree="$WORK/$version"
  nvcc -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
    -I"$tree/extensions/sd15-cuda" -I"$tree/src/platform/native/include" \
    -I"$tree/src/plugins/devices/cuda/native/include" \
    "$tests/sd15_image.cu" -o "$WORK/$version-image"
done
python3 "$tests/sd15_latents.py" "$model" "$WORK/baseline-image" "$WORK/candidate-image"
```

The driver enables all-step output only in the child probes. It checks
20 FP16 states per prompt followed by the complete RGB image. Run the
same pair again with the target's native architecture flag. Compare each
candidate with its own baseline. PTX JIT and native compilation can
produce different FP32 contraction choices even on the same GPU.

### Block scheduling and lifetimes

The plugin binds the supported UNet and VAE topology at load time.
[BlockGraph](../../src/platform/native/include/muxrt/block_graph.hpp)
takes ordered callbacks with explicit tensor dependencies and yield
boundaries. Both phase plans and block graphs use the same last-reader
slot allocator. Each request owns one cursor per graph. Destroying the
cursor drops its live tensor handles. The graph must outlive its cursors.

The UNet output callback commits the DDIM update only after the last
residual block. VAE output is taken once by the image phase. Scheduling
uses the final boundary reported by the cursor. The plugin retains the
implementation of each block and the checkpoint layout checks. The UNet and text encoder
still use plugin-defined wiring.

Build both plugin directories with their respective build.sh scripts.
Use the host with its GPU probe installed next to it.

```sh
python3 replays/benchmarks/native_stock/sd15_blocks.py "$HOST" "$model" \
  "$WORK/baseline/sd15" "$WORK/candidate/sd15"
```

The replay rejects unsupported block types, checks the device reservation
and compares all output bytes by digest in whole-step, single-block and
8 ms cooperative modes. The number of turns in the last mode depends on
device load. The replay expands work counts before comparing phases.

### VAE graph import

The worker reads version 1 of the VAE block sequence from plugin.json during
inspection and execution. The default sequence was captured with AxonMill
c4fea85. An external import replaces it before inspection. The same native
executor serves both cases. See [builder usage](../../builders/graph/README.md#sd15-vae-解码图导入).

```sh
# In the AxonMill checkout
python3 -m axonmill.compilers.export_vae "$model" "$EXPORTS"
# In the MuxRT checkout, with the sd15_image probe built above
python3 replays/benchmarks/native_stock/sd15_import.py "$model" "$EXPORTS" --probe "$PROBE"
```

The replay rebuilds both descriptors from an empty VAE template. It checks
invalid residual edges, mismatched biases and incorrect RGB dimensions.
The optional probe swaps two shape-compatible residuals in a temporary
descriptor. It verifies identical denoising snapshots and different RGB.
Run the probe from the repository root or set MUXRT_TEST_DESCRIPTOR to a
plugin.json path. The production worker always reads its packaged descriptor.
