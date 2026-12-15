# Installed CUDA probe and offline Qwen3 execution

The Linux build at a813a110 includes a separate NVML helper beside
the CLI. The CUDA provider owns GPU inventory, identity, free memory,
process attribution and readiness. The service delegates the installed
health query to the provider. Other requests continue through its
existing external command runner. The native worker samples its own
memory directly when it prepares and verifies the fixed pool.

The probe reserves the driver's reported reserved memory, floors free
bytes to MiB and rounds process allocations up. On the RTX 5060 Ti it
reported 16,311 MiB total and 15,849 MiB usable before the host's own
headroom. All 21 paired free-memory queries differed from nvidia-smi
by 1 MiB. After one warmup, median query times were 25.75 ms for the
helper and 26.90 ms for the previous timeout and nvidia-smi command.
These measurements cover process startup and the query. They do not
establish an inference speedup.

## Checks

The local CUDA 13.0 build used the installed NVIDIA libraries through
LD_LIBRARY_PATH. The archive includes neither checkpoint data nor
cuBLAS. Building the pinned release container on GitHub was outside
this local replay. The preview archive SHA-256 is
`c87921ba0781c17d2c2135b719d5b8b07cba37e659b46d9d2bd2974f01981cb8`.

The unpacked worker reported BF16 GEMM, NVFP4 and SM120 tile support
without initializing CUDA. Both installed recipes returned 5 for
2 + 3 with a private local checkpoint cache and no command-line tools
on PATH. This covers cached execution, not cold network downloads.
The mock driver test checks process list growth, unavailable counters,
invalid memory reports, UUID failures and the two-second watchdog.

## Serial replay

The benchmark harness still queries nvidia-smi to validate the original
control device. A wrapper clears PATH only for the unpacked CLI. The
same driver and cuBLAS library paths remain available for both arms.
The serial benchmark uses the [same workload and archived vLLM
controls](../../README.md) as the parent replay. These measurements
are separate from the six-configuration NVFP4 retention gate.

```sh
T=replays/benchmarks/native_stock
export PYTHONPATH="$PWD/$T"
d=$(mktemp -d)
mkdir "$d/empty"
.github/scripts/package-release.sh cuda13-preview
MUXRT_REQUIRE_NVFP4=1 .github/scripts/smoke-release.sh cuda13-preview
tar -xzf dist/muxrt-cuda13-preview-linux-x86_64.tar.gz -C "$d"
root="$d/muxrt-cuda13-preview-linux-x86_64"
python3 extensions/dense-cuda/tests/paired_recipes.py "$root" "$BF" "$FP"
python3 src/plugins/devices/cuda/native/tests/live_probe.py "$root/bin/muxrt-cuda-probe"
printf '#!/bin/sh\nexport PATH="%s"\nexec "%s" "$@"\n' "$d/empty" "$root/bin/muxrt" >"$d/offline"
chmod +x "$d/offline"
python3 "$T/prefill_slice.py" "$BF" "$d/offline" "$d/bf16-serial.json" --serial --slice-ms 0
python3 "$T/prefill_slice.py" "$FP" "$d/offline" "$d/nvfp4-serial.json" --serial --slice-ms 0
python3 "$T/check_native_probe.py" "$BF" "$FP"
```

The last command checks the archived measurements and worker hash.

| Precision | Phase | MuxRT tokens/s | vLLM tokens/s | Gain |
|---|---|---:|---:|---:|
| BF16 | Prefill | 5649.35 | 5127.85 | 10.17% |
| BF16 | Decode | 53.83 | 48.34 | 11.36% |
| NVFP4 | Prefill | 20683.15 | 15671.50 | 31.98% |
| NVFP4 | Decode | 126.08 | 113.92 | 10.67% |

Both 2,048-token outputs matched the respective vLLM and previous
automatic deployments. The same 11,160 MiB BF16 and 5,589 MiB NVFP4
layouts were selected. Results describe single requests on the measured
card and include different host costs at phase boundaries.
