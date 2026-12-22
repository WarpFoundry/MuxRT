# Changelog

## Unreleased

- The host loads native workers and device providers. Deployments using the retired script adapters must be rebuilt or supplied with native executables.
- Torch Export and ONNX importers and decoder assembly moved to AxonMill. The decoder-builder archive contains the native CUDA worker and ABI files.
- Rust fixtures cover device discovery, admission, model results, warmup, recovery, timeout and teardown. The script HTTP gateway is no longer distributed.

Earlier release notes are available in the Git history through revision 795d1c3a.
