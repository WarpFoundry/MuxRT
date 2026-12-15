# Native Stable Diffusion 1.5 qualification

Measured on 2026-12-15, RTX 5060 Ti 16 GiB, driver 595.112.07. The
`0.2.0-sd` Linux archive from 4464820b has SHA-256
`24d2d6af7df9a96f8649230fd47b878eab16ab7a74ec1f21f841950412860542`.
The installed image command also produced a 512 × 512 RGB PNG for a
lighthouse prompt with 20 steps and seed 43.

## Quality

All three pairs passed the [predefined image gates](../../../docs/native-comparison.md).
Both engines used the same FP16 checkpoint, 512 × 512, the same explicit
initial latent, CFG 7.5, empty negative prompt and 20 deterministic DDIM
updates. The service returned identical RGB bytes to the standalone CUDA
probe, with a conditioning step, 20 denoising steps and an image decode.
See [inputs and reference hashes](fixtures.json), [phase traces, latent
errors and score data](quality.json) and [reproduction](../../../extensions/sd15-cuda/README.md).

| Prompt subject | RGB PSNR (dB) | SSIM | Visual review of both outputs |
| --- | ---: | ---: | --- |
| Red bicycle | 45.55 | 0.99802 | Red bicycle against a wall on a cobbled street |
| Lighthouse | 53.99 | 0.99866 | Red and white striped lighthouse by the sea in watercolor |
| Yellow teapot | 52.01 | 0.99837 | Yellow pot and matching cup on wood, with a second spout-like protrusion in both images |

## Five alternating process pairs

The first fixture is the timing workload. Every process reproduced its
own engine's quality hash. The [raw runs](pairs) contain each of three
resident measurements per process after a first request and a separate
warm-up. [Medians](pairs/summary.json) are over five process medians.
The resident performance target was missed. Native latency was 2.35 times
that of Diffusers. The score includes native JSON transport. No result
caching, cross-request context reuse or CPU offload was used.

| Engine | Launch through first RGB (s) | Resident (s/image) | Images/s | Peak GPU MiB |
| --- | ---: | ---: | ---: | ---: |
| MuxRT | 5.388 | 3.022 | 0.331 | 4162 |
| Diffusers 0.43.0 | 4.189 | 1.288 | 0.776 | 3532 |

Each fresh process starts at controller launch, with warm filesystem
cache. Native startup includes import, resolution and SDK worker load.
Diffusers includes framework imports and pipeline load without Accelerate.
Both return host RGB bytes before timing stops. GPU memory is sampled
every 20 ms via NVML for compute processes in the child process group.
Shorter spikes can be missed. The fixed native grant includes reserved
arena space. GPU monitoring uses the first device on this single-GPU PC.

After creating the reference fixtures as described above, run from the
repository root in the external test environment with the installed binary.

```sh
cargo build --locked --release -p muxrt --example stream_input
python3 replays/benchmarks/native_stock/sd15_bench.py \
  ~/models/stable-diffusion-v1-5 ~/.local/bin/muxrt /tmp/sd15-reference /tmp/sd15-pairs
```

## Installed regression panels

The three text checkpoints passed the [48-request shared
run](previous-text.json), matching the 3,072 isolated tokens at batch
widths up to two. The [Omni and DDPM service](previous-modal.json)
returned all seven replies with maximum DDPM byte error one. The two
panels run separately. Use a temporary filesystem large enough for cached
packages. Earlier attempts using the local /tmp tmpfs failed during
staging, including an explicit out-of-space error on the Qwen3-4B job.

```sh
export TMPDIR=$HOME/.cache
archive=$HOME/.local/share/muxrt/muxrt-0.2.0-sd-linux-x86_64
tests=replays/benchmarks/native_stock
python3 "$tests/shared.py" "$archive/bin/muxrt" ~/models replays/evidence/native-multi/*/a1.json.gz
python3 "$tests/modal.py" "$archive" ~/models/Qwen2.5-Omni-3B ~/models/ddpm-cifar10-32 /path/to/jfk.wav
```
