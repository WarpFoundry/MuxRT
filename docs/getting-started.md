# First local chat

Use a Linux x86_64 machine with one NVIDIA GPU. The tested machine has
an RTX 5060 Ti with 16 GiB of VRAM. Check the driver with `nvidia-smi`.

## From a clean checkout

```sh
git clone https://github.com/WarpFoundry/MuxRT.git
cd MuxRT
sh .github/scripts/package-release.sh 0.2.0 --decoder-only
cd dist
```

Install the [build prerequisites](development.md#build-from-source) on the
build machine. The version in this command names a local archive. For
repeatable results, record `git rev-parse HEAD` alongside its checksum.

## From an archive

Start in the directory containing a trusted archive and its checksum.
Keep the extracted executable, probe and plugins together.

```sh
sha256sum -c muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-decoder-runtime-0.2.0-linux-x86_64.tar.gz
cd muxrt-0.2.0-linux-x86_64
bin/muxrt chat "$HOME/models/Qwen3.5-0.8B" "What is the capital of France?" 16
```

Download the original BF16 checkpoint separately. The directory must
contain its configuration, tokenizer, weight files and any shard index.
The final argument limits generation to 16 tokens. Look for **Paris**
in the answer. A short limit can cut off the next sentence.

## If the first request fails

| Symptom | Check |
|---|---|
| The GPU is missing | Check the NVIDIA driver, device visibility and the probe beside the CLI. |
| Import cannot find a file | Pass the model directory, check the [exact model ID](graph-runtime.md#supported-models) and restore any missing shards. |
| The cache fills the disk | Point `MUXRT_CACHE` at a private writable directory with space for a copy of the weights. |
| A prepared model will not open | Use `chat` for an [AxonMill checkpoint](graph-runtime.md#run-a-verified-hybrid-checkpoint) and [generate](graph-runtime.md#generate-text) for a deployment with its own runtime. |

To move beyond one prompt, see [two models on one GPU](graph-runtime.md#serve-two-decoder-bundles-on-one-gpu).
