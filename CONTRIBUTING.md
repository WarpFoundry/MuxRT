# Contributing to MuxRT

Read the [requirements](docs/requirements.md) and [development plan](docs/development-plan.md). Describe the affected module, its state owner and the public messages or receipts that change. Keep model conversion and graph search in AxonMill. Use Rust for protocol fixtures and C++ or CUDA for native device tests.

```sh
.github/scripts/check-native.sh
cargo fmt --all --check
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo test --workspace --locked
```

For device changes, include the hardware, driver, workload and measured results. Use identical weights, precision, sampling and cache policy for external comparisons. Report security issues through [SECURITY.md](SECURITY.md).
