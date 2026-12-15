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

## NVFP4 mixed quality

The released worker and a private diagnostic each ran the original and
independent panels with one short request followed by a lookup, 64 tokens
per response. The private build widens the eight-channel and striped
RMSNorm sums of squares to FP64, including the warp reductions. Each sum
converts back to FP32 at the existing division. Residual stores, scale
calculation, quantization, weights and greedy decoding remain unchanged.
This experiment tests sensitivity to reduction error. It does not
measure speed or change the distributed worker.

To reproduce, use the parent launcher with the environment changes
above, the extracted math-preview root and a fresh scratch directory.
Run the two workers separately on the same GPU.

```sh
python3 "$T/wide_rms.py" "$root/bin/muxrt" "$d/wide"
for key in release wide; do
    cli="$d/offline"
    if [ "$key" = wide ]; then cli="$d/wide/bin/muxrt"; fi
    mkdir -p "$d/$key/holdout"
    for arm in quality holdout; do
        out="$d/$key"
        if [ "$arm" = holdout ]; then out="$out/holdout"; fi
        python3 "$T/prefill_slice.py" "$FP" "$cli" "$out/nvfp4-quality-final.json" --staggered --mixed --slice-ms 0 "--$arm"
    done
done
python3 "$T/check_wide_rms.py" "$FP"
```

The last command audits the archived runs and exits nonzero on any
regression against the release or any of the six original controls.

| Worker | Original short | Original lookup | Independent short | Independent lookup |
|---|---:|---:|---:|---:|
| Release | 24/32 | 4/32 | 24/32 | 14/32 |
| Wide | 25/32 | 4/32 | 24/32 | 12/32 |

All 8,192 release token IDs matched the prior automatic deployment.
Against the union of six controls the release missed add/6 and lookup
IDs 5, 25 and 35 on the original panel and lookups 2 and 27 on the
independent panel. Repeated original lookups count twice in the table
and once in the ID list. All losses diverged at the first token.
The wide reduction recovered add/6 and gained independent lookup 8,
but lost independent lookups 7, 9 and 23. Its eight remaining misses
also diverged at the first token. Keep the release arithmetic.
