#!/usr/bin/env bash
# Use the generated panels from the joint-client and layer-trace replays.
set -euo pipefail
: "${OUT:?fresh output directory}" "${BF16:?Qwen3-4B directory}" "${BIN:?native-chat CLI}"
: "${PANELS:?original four panels}" "${THIRD:?layer-trace output}" "${FOURTH:?joint-client output}"
T=$PWD/replays/benchmarks/native_stock
mkdir -p "$OUT/bin"
cp "$BIN" "$OUT/bin/muxrt"
sh extensions/dense-cuda/build.sh "$OUT/plugins"
profile="$OUT/plugins/qk-norm"
"$profile/worker" --inspect "$BF16" "$profile/plugin.json" | jq .target > "$OUT/full.json"
jq -e '.chunk==1024' "$OUT/full.json"
unset MUXRT_CPU_PLACEMENT
cmd=(python3 "$T/channel_bench.py" native "$OUT/bin/muxrt" "$BF16")
"${cmd[@]}" "$PANELS/panel.json" "$OUT/paired.json" --paired --repeats 2
"${cmd[@]}" "$FOURTH/fresh-plain.json" "$OUT/panel.json" --repeats 0 \
    --extra-panel "$FOURTH/fresh-prefix.json" --extra-panel "$PANELS/panel.json" \
    --extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" \
    --extra-panel "$PANELS/held-prefix.json" --extra-panel "$THIRD/fresh-plain.json" \
    --extra-panel "$THIRD/fresh-prefix.json"
"${cmd[@]}" "$FOURTH/sequence.json" "$OUT/sequence.json" --sequence --repeats 0
