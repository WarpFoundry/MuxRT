# Native FP4 conversion on RTX 5060 Ti

The mixed worker now defaults to `-arch=sm_120a`. In the tested CUDA 13.0
toolkit this produces a native Blackwell image and includes compute_120
PTX. Set `MUXRT_CUDA_ARCH=sm_120` to reproduce the earlier portable target.
The experimental gate replay keeps its previous target. No model data,
routing policy, input quantization or reduction order changed.

## What the target changes

The FP4 projection reads two codes in a byte. In this toolkit the
architecture-specific build converts both directly to FP16 via
`cvt.rn.f16x2.e2m1x2`. The generic target emulates the conversion.
Run `bash ptx.sh` here to check the code emitted for the CUDA intrinsic.
The probe describes the compiler output for the conversion. Other
target-specific instruction choices may contribute to runtime changes.

[Earlier matrix tests](../mx-span/) also changed the compiler target.
This comparison leaves the source and [preload plan](../dynamic-preload/)
fixed. Each timing is a single measured trace in ms. The first pair of
columns totals grouped and individual routed projections during prefill.
The last pair sums all kernels over the 15 decode intervals.

| Tokens | Routed prefill | All prefill | All decode |
|---:|---:|---:|---:|
| 16 | 20.78 / 12.98 | 41.21 / 33.41 | 195.65 / 184.91 |
| 128 | 104.11 / 62.50 | 208.65 / 166.97 | 198.81 / 188.05 |
| 512 | 388.65 / 226.81 | 829.07 / 666.41 | 208.56 / 197.71 |

Values show [generic](../projection-span/) / packaged. A native-only
build using `-gencode arch=compute_120a,code=sm_120a` reached 666.57 ms
of total kernel time at 512 tokens. Its installed descriptor matches
the packaged worker's. Both matched the generic trace on all nine
prompts, token sequences and emitted scores. Trace totals exclude
idle gaps and transfers.

## Service and accuracy

One uninstrumented process ran five rounds. Each round included two
warmups and one timed request at each length. All 45 requests returned
the same generated IDs and scores as the archived generic worker.
These are medians for MuxRT only. The [pressure record](pressure.json)
shows 87.28 ms of median I/O stall at 512 tokens and 6,735 MiB peak
anonymous host memory. Initial startup through first response took
44.34 seconds, separate from the warm medians below.

| Input tokens | Device prefill ms | Client TTFT ms | Decode tokens/s |
|---:|---:|---:|---:|
| 16 | 62.48 | 63.00 | 67.66 |
| 128 | 250.00 | 250.44 | 69.49 |
| 512 | 835.56 | 836.01 | 67.89 |

Scored resume matched uninterrupted generation at 16, 128, 512, 513
and 1,009 tokens. Both independent builds reproduced the installed
worker digest. All original input hashes matched before and after testing.

Both panels retained every original answer, including incorrect
answers. The development vocabulary digest matched across all
95,354,880 FP32 scores. The [ordered comparison](grades.json)
shows 245 correct development answers and 248 correct holdout
answers. Nine and eleven respectively were missed despite a correct
answer in both [archived Flare passes](../gb206-replay/).
Independent precision equivalence and speed parity remain unverified.

## Reproduction

From the repository root, make the nlohmann headers available, set
CUDA_HOME and use a fresh output directory. Use the source checkpoint,
frozen panel directory and AxonMill layout from the [previous replay](../projection-span/).

```bash
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
d="$e/native-fp4"
unset MUXRT_CUDA_ARCH
export MUXRT_MODEL_PLUGINS="$OUT/plugins" MUXRT_LOCAL_STORAGE=reference
export MUXRT_CACHE="$OUT/cache"
bash "$e/verify-input.sh" "$MODEL"
bash "$mm/build.sh" "$MUXRT_MODEL_PLUGINS" "$e/dynamic-preload/preload.json"
bash "$mm/check-rebuild.sh" "$e/dynamic-preload/preload.json"
"$HOST" import "$MODEL" "$OUT/fat" --context-tokens 2048 --max-sessions 1
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -arch=sm_120a \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    "$mm/stream.cu" -o "$OUT/stream"
bash "$d/panel.sh" "$OUT/stream" "$MODEL" "$LAYOUT" "$OUT/fat/package/plugin.json" "$PANELS" "$OUT/results"
bash "$mm/check-experts.sh" "$MODEL" "$LAYOUT"
MUXRT_PROBE_SCOPE=1 systemd-run --user --scope --quiet -p MemoryMax=18G \
    -p MemorySwapMax=512M "$CLIENT" probe-muxrt 5 "$HOST" "$OUT/fat"
bash replays/benchmarks/decoder_panel/check-resume.sh "$HOST" "$OUT/fat" --scores
bash "$e/verify-input.sh" "$MODEL"
bash "$d/check.sh"
```

For the two separate [CUPTI traces](../../../../benchmarks/decoder_panel/q4-speed/)
run muxrt mode with round zero and 4096 output bytes. Use the
[wave aggregation script](../exact-products/waves.sh) to reproduce
the TSVs. The replay uses a per-process 18 GiB memory cap and 512 MiB
swap allowance. Raw score vectors pass through a pipe and are discarded.
