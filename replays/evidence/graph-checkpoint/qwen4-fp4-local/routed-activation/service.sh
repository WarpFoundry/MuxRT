#!/usr/bin/env bash
# Run from the revision introducing this comparison with CUDA_HOME set.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected MODEL' >&2; exit 2; }
model=$(realpath -e "$1")
d=$(dirname "$(realpath -e "$0")")
cd "$d/../../../../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export CARGO_TARGET_DIR="$tmp/target" MUXRT_LOCAL_STORAGE=reference
cargo build --release --locked --manifest-path replays/benchmarks/decoder_panel/q4-speed/Cargo.toml
cargo build --release --locked -p muxrt --bin muxrt --features native-chat
host=$tmp/target/release/muxrt
client=$tmp/target/release/q4-speed
mm=extensions/mixed-moe
verify(){ bash "$d/../verify-input.sh" "$model" |cmp - "$d/../first-mix/verified.txt"; }
verify
root=$PWD
export MUXRT_MODEL_PLUGINS="$tmp/plugins" MUXRT_CACHE="$tmp/cache"
dest=$MUXRT_MODEL_PLUGINS/mixed-moe
mkdir -p "$dest"
(
    cd "$d/../joint-tiles"
    . "$d/sources.sh"
    patch --batch --fuzz=0 -p1 -d "$tree/$mm" <"$d/round.patch"
    "$CUDA_HOME/bin/nvcc" -DMUXRT_EXPERIMENTAL_GATE_REPLAY -I"$tree/$mx" -std=c++17 -O3 --default-stream per-thread \
        -gencode arch=compute_120a,code=sm_120a -I"$tree/src/platform/native/include" \
        -I"$tree/src/plugins/devices/cuda/native/include" -I"$tree/src/plugins/llm/execution/native/include" \
        "$tree/$mm/worker.cu" -o "$dest/worker"
)
strip --strip-debug "$dest/worker"
cp "$tmp/plugin.json" "$dest/plugin.json"
(cd "$tmp";sha256sum target/release/{muxrt,q4-speed} plugins/mixed-moe/{plugin.json,worker}) >"$tmp/binaries.sha256"
bash "$tmp/src/$mm/check-plan.sh" "$MUXRT_MODEL_PLUGINS" "$model"
"$host" import "$model" "$tmp/deploy" --context-tokens 2048 --max-sessions 1
for name in first second;do
    systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 \
        env MUXRT_PROBE_SCOPE=1 "$client" probe-muxrt 5 "$host" "$tmp/deploy" >"$tmp/$name.jsonl"
    jq -c '.result.ids' "$tmp/$name.jsonl"|cmp - <(gzip -dc "$d/speed1.jsonl.gz"|jq -c '.token_ids')
    jq -es --slurpfile base "$tmp/first.jsonl" --slurpfile panel "$d/../../hyperflare-baseline/samples.json" \
        -f "$d/../routed-batches/timing.jq" "$tmp/$name.jsonl"
done
verify
