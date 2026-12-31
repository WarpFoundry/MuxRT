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
tree=$tmp/src
mkdir "$tree"
git archive 1f952c6e "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include |tar -x -C "$tree"
bash "$tree/$mm/build.sh" "$tmp/base-plugins" "$d/../input-cache/inputs.json"
cp -r "$tmp/base-plugins" "$tmp/pin-plugins"
jq --slurpfile plan "$d/plan.json" '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$tmp/pin-plugins/mixed-moe/plugin.json"
(cd "$tmp";sha256sum target/release/{muxrt,q4-speed} {base,pin}-plugins/mixed-moe/{plugin.json,worker}) >"$tmp/binaries.sha256"
cmp "$tmp/"{base,pin}-plugins/mixed-moe/worker
for variant in base pin;do
    export MUXRT_MODEL_PLUGINS="$tmp/$variant-plugins" MUXRT_CACHE="$tmp/$variant-cache"
    bash "$tree/$mm/check-plan.sh" "$MUXRT_MODEL_PLUGINS" "$model"
    "$host" import "$model" "$tmp/$variant-deploy" --context-tokens 2048 --max-sessions 1
done
for name in base1 pin1 pin2 base2;do
    variant=${name%?}
    echo "$name"
    export MUXRT_MODEL_PLUGINS="$tmp/$variant-plugins" MUXRT_CACHE="$tmp/$variant-cache"
    systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 \
        env MUXRT_PROBE_SCOPE=1 "$client" probe-muxrt 5 "$host" "$tmp/$variant-deploy" >"$tmp/$name.jsonl"
    jq -es --slurpfile base <(gzip -dc "$d/../input-cache/inputs1.jsonl.gz") \
        --slurpfile panel "$d/../../hyperflare-baseline/samples.json" \
        -f "$d/../routed-batches/timing.jq" "$tmp/$name.jsonl"
done
cat "$tmp"/{base,pin}{1,2}.jsonl |jq -es -f "$d/../packed-scale/service.jq"
verify
