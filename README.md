# MuxRT

MuxRT is a native inference engine for BF16 autoregressive text generation on a single NVIDIA CUDA GPU. The Rust host owns scheduling and resource admission. Native workers own execution and session state. Model packages carry their execution plan, weights and operator implementations.

**Preview status.** The [release target](docs/requirements.md#hyperflare-基线验收) is to match or beat Hyperflare on both first-token and decode latency while retaining correct answers. In [installed-package tests](replays/evidence/graph-checkpoint/hyperflare-bf16/prefill-replay/), the default build missed the 512-token first-response target and lost correct answers. An experimental worker met the measured timing targets but also lost correct answers. The [local greedy peer](replays/evidence/graph-checkpoint/hyperflare-bf16/greedy/) returned different scores across runs, so neither package passed joint validation.

## Generate text

With a native chat installation, pass a local checkpoint directory directly. The [hybrid CUDA profile](extensions/hybrid-cuda/) supports the text path of Qwen3.5-0.8B. No offline graph conversion is required.

```sh
bin/muxrt chat ~/models/Qwen3.5-0.8B "中国的首都是哪里？" 24
```

Use a trusted, prepared decoder directory containing bin/muxrt, the device probe, tokenizer, deployment descriptor and package.

```sh
decoder/bin/muxrt generate decoder "The capital of France is" 12
```

For Torch Export and ONNX inputs, prepare the directory with AxonMill on a build machine. The runtime and the native CUDA worker are distributed separately from the offline frontends. See [deployment](docs/graph-runtime.md).

## Develop

Use Linux x86_64, Rust 1.88 or newer, a C++17 compiler and nlohmann JSON headers. Building CUDA artifacts also requires the CUDA toolkit. The project includes a native test process that exercises real host and SDK transports.

```sh
.github/scripts/check-native.sh
cargo test --workspace --locked
cargo build --locked --release -p muxrt --bin muxrt
```

The [product](src/products/muxrt) uses [platform crates](src/platform/crates) and [native plugins](src/plugins). See the [requirements](docs/requirements.md), [development plan](docs/development-plan.md), [validation log](docs/acceptance.md), [security policy](SECURITY.md) and [Apache 2.0 license](LICENSE).
