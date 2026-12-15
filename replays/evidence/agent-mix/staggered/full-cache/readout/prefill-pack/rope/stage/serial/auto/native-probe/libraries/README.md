# CUDA 13 libraries in the user directory

The math-preview release built from the changes in 69fae34c ran on
the same RTX 5060 Ti with locally installed NVIDIA libraries in
`~/.local/share/muxrt/optional/cublas-13/lib`. The archive excludes
these libraries. The [parent procedure](../README.md) applies with
`math-preview` as the build name and this additional line before
exporting the empty PATH in the launcher.

```sh
unset CUDA_HOME LD_LIBRARY_PATH MUXRT_CUBLAS_ROOT XDG_DATA_HOME
```

The external harness retained its tools. The installed worker reported
all three flags true with the private installation and false with an
empty data directory and no system cuBLAS. Offline recipe tests passed
in BF16 followed by NVFP4.

| Precision | Phase | MuxRT tokens/s | Archived vLLM tokens/s | Gain |
|---|---|---:|---:|---:|
| BF16 | Prefill | 5643.37 | 5127.85 | 10.05% |
| BF16 | Decode | 53.80 | 48.34 | 11.29% |
| NVFP4 | Prefill | 20788.33 | 15671.50 | 32.65% |
| NVFP4 | Decode | 125.94 | 113.92 | 10.55% |

Both runs matched all 2,048 generated token IDs against the respective
vLLM 0.35.0 control and previous automatic release. The [serial
protocol](../../../README.md) includes different host timing costs.
These unlabeled prompts cannot establish task accuracy. The separate
NVFP4 retention check still has six misses across its controls.

Verify the archived runs against both local checkpoints from the repo root.

```sh
python3 replays/benchmarks/native_stock/check_native_probe.py --libraries "$BF" "$FP"
```
