# MuxRT

MuxRT is a native inference engine for BF16 autoregressive text generation on a single NVIDIA CUDA GPU. The Rust host owns scheduling and resource admission. Native workers own execution and session state. Model packages carry their execution plan, weights and operator implementations.

**Preview status.** On Qwen3.5-0.8B, the [default CUDA package](replays/evidence/graph-checkpoint/hyperflare-bf16/multiarch-service/) passed all 24 first-token and decode latency comparisons on an RTX 5060 Ti with cuBLAS 13. On the same 384 questions, MuxRT answered 108 correctly and the [local Hyperflare configuration](replays/evidence/graph-checkpoint/hyperflare-bf16/greedy/) answered 106 correctly. MuxRT missed two answers the peer got right in this run and one more across previous runs. The [release criteria](docs/requirements.md#hyperflare-基线验收) remain unmet.

## Supported models

See the [model support matrix](docs/graph-runtime.md#supported-models) for exact checkpoint names, tested input formats and limitations. Direct BF16 text generation covers Qwen3.5 (0.8B and 4B), Qwen3 (0.6B and 4B) and SmolLM2-Instruct (135M and 1.7B).

## Generate text

With a native chat installation, pass a local checkpoint directory directly. The [hybrid CUDA profile](extensions/hybrid-cuda/) supports the text paths of Qwen3.5-0.8B and Qwen3.5-4B. No offline graph conversion is required.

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
