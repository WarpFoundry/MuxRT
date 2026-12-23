# Development

Use the [source map](repository-layout.md) to locate the module responsible
for the change. Keep model-specific state in the model implementation.

- For a host change, run the native checks and workspace tests.
- For a device change, exercise the selected plan on hardware and record driver, memory use and fallback behavior.
- For a support change, update the [runtime guide](graph-runtime.md#supported-models) and check the generated release notes with `bash .github/scripts/decoder-notes.sh docs/graph-runtime.md`.

Follow [contributing](../CONTRIBUTING.md) for review and
[benchmarks](benchmarks.md) for performance claims.

## Build from source

Use Linux x86_64, Rust 1.88 or newer, a C++17 compiler and nlohmann JSON headers. Building CUDA artifacts also requires the CUDA toolkit. The project includes a native test process that exercises real host and SDK transports.

```sh
.github/scripts/check-native.sh
cargo test --workspace --locked
cargo build --locked --release -p muxrt --bin muxrt --no-default-features --features scheduler,decoder-chat
```

To create the runtime archive under `dist/`, run `sh .github/scripts/package-release.sh 0.2.0 --decoder-only` on a CUDA build machine. Use a clean checkout so the archive matches the source revision.
