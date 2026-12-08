# MuxRT

MuxRT is a modular inference runtime for Linux PCs that need to run several models on the same hardware. Its Rust scheduler decides when each model can run and reserves memory for it on the GPU or NPU. Each model runs in its own worker process.

Model implementations are distributed separately. A model package supplies the code, weights, operators, and device requirements. Applications can drive a model through the Rust SDK or share a scheduler through a local service with native, OpenAI-compatible, and Anthropic-compatible HTTP routes.

## Quick start

With Rust, Cargo, and Python 3 installed, run the included CPU example from the repository root. It projects two vectors and returns the normalized result `[[1, 0], [0, 1]]`.

```sh
cargo build --release --locked --bin muxrt
target/release/muxrt run tests/fixtures/linear/catalog.json < tests/fixtures/linear/requests.jsonl
```

## Layout

```
platform/   the engine: Rust crates, Python runtime and plugin SDK, native SDK headers
plugins/    plugin units: devices/, llm/, common/, protocols/
products/   muxrt/: the shipped composition, crate, binaries, tools and examples
tests/      shared tests, fixtures and archived measurements
docs/       guides and records
```

Dependencies point one way: product → plugins → platform. See [repository layout](docs/repository-layout.md).

## Documentation

- [Deploy models and configure device memory](docs/deployment.md)
- [Use the SDK, HTTP API, and logs](docs/interfaces.md)
- [Run models and configure caching](docs/running-models.md)
- [Package models, operators, and device plugins](docs/model-packages.md)
- [Engine layers and scheduling](docs/multi-model-execution.md), [source tree](docs/repository-layout.md), and [requirements](docs/requirements.md)
- [Platform, plugin and product boundaries](docs/repository-layout.md#three-layers)
- [Validation on real hardware](docs/acceptance.md) and [benchmark results](docs/results.md)
