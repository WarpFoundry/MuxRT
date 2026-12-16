# BF16 projection parity across prefill and decode

The [answer replay](../completion-slack/README.md) changes where prefill
ends while keeping the first four generated IDs fixed. On an RTX 5060 Ti,
a separate instrumented resident run captured the last five rows at
eight points per layer. Graph capture was disabled for host copies.
For the 57-token prompt and the 58-token extension, the prompt's last
row agreed at every point across 24 layers. For token 58, the first
layer's normalized input matched, then 6 of 6144 QKV elements differed.
The first attention output matched despite those changes. The output
projection differed in 4 elements. Routing all four projections through
a zero-padded 16-row GEMM made the sampled rows for positions 58–61
match across all layers. These observations motivated two independent
replayable checks below. The instrumented build is excluded from timing.

## Kernel check

[CUDA 13.0.88 results](phase.csv) compare each active width to the same
rows of a 64-row zero-workspace cuBLAS product with full reductions.
The existing strided FP32 tree differed in 587 of 389120 BF16 elements
across the 32 comparisons, which include repeated rows. Standalone
packed decode matched resident decode exactly. An experimental warp
computing eight outputs with BF16 MMA matched prefill in every case.
The test fails on either control mismatch or a guard row overwrite.

Times in microseconds are medians of five 50-launch samples on reused
resident weights. MMA won 2/8, 4/8, 7/8 and 7/8 shapes at widths 1–4.
These are warm kernel measurements, with no compressed MMA or service
speed claim. Other devices and cuBLAS versions may choose different
reductions.

## Service check

The [experimental worker](mma.json.gz) uses the narrow kernel only for
resident row projections with no encoded tile pointer. The stock host,
checkpoint, full BF16 reductions, seed and requests match the earlier
[resident control](../completion-slack/answer/resident.json.gz).
The worker used the ordinary graph path with no intermediate copies.
The fifth prediction was 34 at all five boundaries, versus 34, 34,
33, 34, 34 previously. All six full trials still gave 126723 instead
of 126713. This removes the observed sensitivity on this input without
recovering the answer. No accuracy gain or baseline pass follows.
Mixed layouts are outside this experiment. The shipping worker is unchanged.

## Reproduce

From the repo root with the same CUDA, cuBLAS, FlashInfer and CUTLASS
environment as the calibration run, set BIN to the release host.

```sh
T=replays/benchmarks/native_stock
D=$(mktemp -d)
nvcc -O3 -std=c++17 --default-stream per-thread -arch=native \
  -Isrc/plugins/devices/cuda/native/include -I"$MUXRT_CUBLAS_ROOT/include" \
  "$T/bf16_phase.cu" -ldl -o "$D/phase"
"$D/phase"
mkdir -p "$D/extensions" "$D/app/bin"
cp "$BIN" "$D/app/bin/muxrt"
ln -s "$PWD/src" "$D/src"
cp -R extensions/dense-cuda "$D/extensions/"
cp "$T/bf16_narrow.cuh" "$D/extensions/dense-cuda/"
patch -d "$D" -p0 < "$T/bf16_phase.patch"
(cd "$D" && sh extensions/dense-cuda/build.sh "$D/app/plugins")
python "$T/replay_answer.py" --binary "$D/app/bin/muxrt" \
  "$HOME/models/SmolLM2-1.7B-Instruct" extensions/dense-cuda/plain/plugin.json \
  5328 20261217 add/1 --prefix 4
```
