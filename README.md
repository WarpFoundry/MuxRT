# MuxRT

MuxRT is a modular inference runtime for Linux PCs that run several models on the same
hardware. A Rust scheduler decides when each model may run and reserves memory for it.
Each model runs in its own worker process.

The first release supports multiple models on **one NVIDIA CUDA GPU**. The device plugin
interfaces leave room for future Ascend and AMD GPU backends. Neither backend is implemented.

Model implementations ship separately. A model package supplies code, weights, operators
and device requirements. Applications drive a model through the Rust SDK, or share one
scheduler through a local service with native, OpenAI-compatible and Anthropic-compatible
HTTP routes.

> **Status: 0.x preview.** Until 1.0, the catalog and manifest formats, the socket and
> HTTP routes, the Rust SDK and the native step ABI may change between minor releases.
> Breaking changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Requirements and hardware

| Component | Requirement |
|---|---|
| OS | Linux x86_64 |
| Build | Rust 1.88 or newer, Cargo, a C++17 compiler for native model operators |
| Native CUDA SDK and service | NVIDIA driver, device tools and the libraries required by the prepared executable |
| Bundled CPU example | Python 3 standard library (3.12 is tested) |
| HTTP gateway, test suite | `pip install -r requirements/service.txt` |
| Optional Python CUDA workers | `pip install -r requirements/cuda.txt` (PyTorch 2.8, CUDA 12.8 driver) |

| Device | State | Verified on |
|---|---|---|
| NVIDIA CUDA GPU | Supported; BF16 language, embedding, speech and diffusion models | RTX 5060 Ti 16 GB (sm_120) |
| Intel NPU | Experimental only, outside the first release | Core Ultra 7 265K |
| CPU | Example and test path only | — |

The `muxrt` crate registers CUDA by default. Build with
`cargo build --locked -p muxrt --features intel-npu` to include the experimental Intel
provider. This flag controls the Rust product only. Python tools use their own plugin
composition. A workspace build also builds the individual plugin crates.

Other NVIDIA GPUs supported by PyTorch 2.8 are expected to work but have not been
measured. Results are recorded in [docs/acceptance.md](docs/acceptance.md).

## Native execution

The SDK can drive one compiled model without the shared scheduler. Build it with
`cargo build --locked -p muxrt --no-default-features --lib`. Build the shared service
with `cargo build --locked -p muxrt --release --bin muxrt`. Both paths accept
[local native releases](docs/cloud-releases.md#local-native-executables) without a
Python interpreter. Python workers and the HTTP gateway have separate dependencies.

The service chooses a ready instance and reserves its first request. The
[instance selector](src/platform/crates/instance-batch) proposes compatible rows using
the worker’s next-step work limits. Machine control admits a prefix within time and
memory budgets. The [native generation example](src/products/muxrt/examples/native_generation)
uses chunked prefill, logical cache pages and a CUDA attention kernel. Other model
families can expose their own units or use a single forward call.

## Quick start

With Rust, Cargo and Python 3 installed, run the bundled CPU example from the repository
root. It projects two vectors and prints the normalized result `[[1, 0], [0, 1]]`.

```sh
cargo build --release --locked --bin muxrt
target/release/muxrt run tests/fixtures/linear/catalog.json < tests/fixtures/linear/requests.jsonl
```

Or, without Rust, use a Linux x86_64 archive from the GitHub Releases page (built on
Ubuntu 24.04, glibc 2.39). Keep `bin/` and `src/` together: the binary finds its Python
runtime through the `src/` tree beside it.

```sh
sha256sum -c muxrt-VERSION-linux-x86_64.tar.gz.sha256
tar -xzf muxrt-VERSION-linux-x86_64.tar.gz && cd muxrt-VERSION-linux-x86_64
bin/muxrt run tests/fixtures/linear/catalog.json < tests/fixtures/linear/requests.jsonl
```

Next steps: [chat with a Hugging Face model in 30 minutes](docs/first-chat.md), [run real
models](docs/running-models.md), [deploy and set memory quotas](docs/deployment.md), [use the
SDK and HTTP API](docs/interfaces.md).

## Layout

All core code lives under `src/`, split by layer. Dependencies point one way: product → plugins → platform.

```
src/
  platform/   the engine: Rust crates, Python runtime and plugin SDK, native SDK headers
  plugins/    plugin units: devices/, llm/, common/, protocols/
  products/   muxrt/: the shipped composition, crate, binaries, tools and examples
tests/        automated tests, shared harness and fixtures
replays/      hardware and model replays, benchmarks, recorded evidence
docs/         guides, architecture and records
```

[docs/repository-layout.md](docs/repository-layout.md) says what belongs in each layer and
how the boundaries are enforced.

## Testing

```sh
python3 -m venv .venv && .venv/bin/pip install -r requirements/service.txt
cargo test --workspace --locked                  # Rust unit and integration tests
cargo build --workspace --all-targets --locked   # host binary and SDK examples
.venv/bin/python -m tests -j 8                   # every automated Python module
.venv/bin/python -m unittest tests.boundaries.layers   # layer boundary check alone
```

`python -m tests` runs each module in its own interpreter and reports modules that need an
absent optional dependency (torch, onnxruntime, a system header) as skipped; pass
`--strict` to fail on skips, or substrings to filter. Modules drive the debug build; `--profile
release` drives a `cargo build --release --workspace --all-targets` instead. Trials that need a GPU, NPU or
downloaded checkpoints live in [replays/](replays/README.md) and run by hand.

## Documentation

[docs/README.md](docs/README.md) indexes every document: guides, architecture, the
requirements baseline and the measurement records.

## Security and contributing

Model packages, catalog adapters and device plugins run code with your user's
permissions, and the local socket and HTTP gateway have no authentication. Read
[SECURITY.md](SECURITY.md) before serving untrusted packages or exposing a port, and report
vulnerabilities privately as described there. [CONTRIBUTING.md](CONTRIBUTING.md) covers the
layer rules, build steps and commit conventions.

## License

MuxRT is licensed under the [Apache License 2.0](LICENSE).
