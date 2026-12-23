# Development

Start with the [build prerequisites and commands](../README.md#develop).
Use the [source map](repository-layout.md) to locate the module responsible
for the change. Keep model-specific state in the model implementation.

- For a host change, run the native checks and workspace tests.
- For a device change, exercise the selected plan on hardware and record driver, memory use and fallback behavior.
- For a support change, update the [runtime guide](graph-runtime.md#supported-models) and check the generated release notes with `bash .github/scripts/decoder-notes.sh docs/graph-runtime.md`.

Follow [contributing](../CONTRIBUTING.md) for review and
[benchmarks](benchmarks.md) for performance claims.
