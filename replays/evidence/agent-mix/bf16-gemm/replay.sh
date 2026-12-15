#!/usr/bin/env bash
# After the layer-trace replay, use a separate build directory under OUT.
set -euo pipefail
: "${OUT:?layer-trace output}" "${BLAS:?cuBLAS 13 root with include and lib}"
: "${BF16:?Qwen3-4B}" "${PANELS:?four original panels}"
T=replays/benchmarks/native_stock
work="$OUT/blas"
mkdir "$work"
cp -r "$OUT/native"/{src,extensions,bin} "$work/"
git -C "$work" apply --unidiff-zero "$PWD/replays/evidence/agent-mix/bf16-gemm/gemm.diff"
export BLAS
unset MUXRT_CPU_PLACEMENT
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
python3 "$T/phase_bench.py" native "$work/bin/muxrt" "$BF16" "$work/phase.json" --audit-config --repeats 1
python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$BF16" "$PANELS/panel.json" "$work/panel.json" --repeats 0 \
    --extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" \
    --extra-panel "$PANELS/held-prefix.json" --extra-panel "$OUT/fresh-plain.json" --extra-panel "$OUT/fresh-prefix.json"
