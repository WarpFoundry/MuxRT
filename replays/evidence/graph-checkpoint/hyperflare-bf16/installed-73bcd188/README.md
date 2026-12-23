# Installed continuation and isolation checks · 24 December 2026

The local MuxRT 0.2.0 candidate from 73bcd188 and the installed
[AxonMill 0.1.0 wheel](https://github.com/WarpFoundry/AxonMill/commit/de6a135)
passed the following checks on one RTX 5060 Ti 16 GiB. These are local
builds with Rust 1.100.1 and CUDA 13. The release workflow uses a different
toolchain. [Package hashes](packages.sha256) identify the tested files.

| Qwen3.5 BF16 | Prefill policy | Imports | Scored continuation cases |
|---|---|---|---:|
| [0.8B](run0.8.json) | Worker default | Torch Export, ONNX | 10 |
| [2B](run2.json) | matrix, graph rounding | Torch Export, ONNX, single bundle | 15 |
| [4B](run4.json) | mixer-matrix, graph rounding | Torch Export, ONNX | 10 |

The installation passed smoke-decoder.sh with aligned prefill required.
Checkpoint file hashes matched the earlier installations for all three
sizes. The two 2B export commands agreed on the execution settings and
all three file hashes. Each deployment supported two sessions at context
1,024. The test verified uninterrupted versus 1 + 7 + 8 generated tokens
at input lengths 16, 128, 512, 513 and 1,009. Each report retains one copy
after comparing all import results including log probabilities.

The [shared service](lifecycle.json) ran 300 cycles using the 0.8B Torch
Export and 2B ONNX imports with cancellation, isolated output checks and
continuation. Both worker memory readings stayed constant across 118
samples each, at 2,286 and 5,582 MiB. This sampled test cannot exclude
transient peaks. It does not measure Hyperflare parity or answer quality.

## Reproduce

Build both decoder archives from a clean MuxRT checkout with
`.github/scripts/package-release.sh 0.2.0 --decoder-only` and
`.github/scripts/package-graph-builder.sh 0.2.0 --decoder-only`.
Use the host installed by `MUXRT_REQUIRE_ALIGNED_PREFILL=1 .github/scripts/smoke-decoder.sh 0.2.0 dist NEW_DIR`.
Prepare the three checkpoints with AxonMill hybrid-bundle at capacity
1024 and --paired. Pass no extra options for 0.8B. For the other two
pass --graph-rounding and --prefill-tail with the indicated policy.
Repeat 2B without --paired to create single2 and single2.json.
With B pointing to [the decoder panel](../../../../benchmarks/decoder_panel/)
run the following commands in the directory containing the exports.

```sh
export MUXRT_LOCAL_STORAGE=reference
bash "$B/lifecycle.sh" "$HOST" pair0.8/pt2 pair2/onnx 300 --resume >lifecycle.json
bash "$B/check-installed-graphs.sh" "$HOST" pair0.8 manifest0.8.json >run0.8.json
bash "$B/check-installed-graphs.sh" "$HOST" pair2 manifest2.json single2 single2.json >run2.json
bash "$B/check-installed-graphs.sh" "$HOST" pair4 manifest4.json >run4.json
```

Run `bash check.sh` here to verify the archived records without a GPU.
This checks the retained results and manifest relationships. Rechecking
the actual files and comparison across imports requires the live commands.
