# Changelog

## Unreleased

- Record six installed prefill and memory runs and the Qwen3.5-4B retest against Hyperflare. All 48 timing checks passed on 4B. Four previously correct answers were lost across the two panels.

- Verify Qwen3.5-2B direct and exported text checkpoints on the 0.2.0 runtime. The original package guide listed eight checkpoints.
- Add separate-run stage measurements for Qwen3.5-2B and 4B. Both miss some reference answers.

## 0.2.0

- Support grouped recurrent heads for direct and AxonMill hybrid checkpoints.
- Use the installed decoder guide as the model support matrix for release notes.

- The decoder-only runtime now builds the text chat and checkpoint import commands without the optional image, audio and attachment adapters.
- Hybrid prefill can run independent gate projections and recurrent updates concurrently on supported NVIDIA devices.

- The host loads native workers and device providers. Deployments using the retired script adapters must be rebuilt or supplied with native executables.
- Torch Export and ONNX importers and decoder assembly moved to AxonMill. The decoder-builder archive contains the native CUDA worker and ABI files.
- Rust fixtures cover device discovery, admission, model results, warmup, recovery, timeout and teardown. The script HTTP gateway is no longer distributed.

Earlier release notes are available in the Git history through revision 795d1c3a.
