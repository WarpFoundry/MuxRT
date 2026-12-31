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
bash "$d/../verify-input.sh" "$model" |cmp - "$d/verified.txt"
for variant in base candidate; do
    rev=HEAD
    if [[ $variant == base ]]; then rev=317f9c50; fi
    tree=$tmp/$variant-src
    mkdir "$tree"
    git archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include | tar -x -C "$tree"
    export MUXRT_MODEL_PLUGINS="$tmp/$variant-plugins" MUXRT_CACHE="$tmp/$variant-cache"
    flags=()
    if [[ $variant == candidate ]]; then flags=(--retain-experts); fi
    bash "$tree/$mm/build.sh" "${flags[@]}" "$MUXRT_MODEL_PLUGINS" "$d/../input-cache/inputs.json"
    bash "$mm/check-plan.sh" "$MUXRT_MODEL_PLUGINS" "$model"
    "$host" import "$model" "$tmp/$variant-deploy" --context-tokens 2048 --max-sessions 1
done
for name in base1 candidate1 candidate2 base2; do
    variant=${name%?}
    export MUXRT_MODEL_PLUGINS="$tmp/$variant-plugins" MUXRT_CACHE="$tmp/$variant-cache"
    systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 \
        env MUXRT_PROBE_SCOPE=1 "$client" probe-muxrt 5 "$host" "$tmp/$variant-deploy" >"$tmp/$name.jsonl"
    jq -es --slurpfile base <(gzip -dc "$d/../input-cache/inputs1.jsonl.gz") \
        --slurpfile panel "$d/../../hyperflare-baseline/samples.json" \
        -f "$d/../routed-batches/timing.jq" "$tmp/$name.jsonl"
done
cat "$tmp"/{base,candidate}{1,2}.jsonl | jq -es -f "$d/../packed-scale/service.jq"
bash "$d/../verify-input.sh" "$model" |cmp - "$d/verified.txt"
