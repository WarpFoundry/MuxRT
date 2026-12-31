#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader |sed -n 1p)
mm=extensions/mixed-moe
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){ bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt; }
for name in base tile queues;do
    tree=$tmp/$name-src
    mkdir "$tree"
    git -C "$root" archive cab93aa7 "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include |tar -x -C "$tree"
    if [[ $name == tile ]];then
        patch --batch -s --fuzz=0 -p1 -d "$tree/$mm" <tile.patch
    elif [[ $name == queues ]];then
        gzip -dc queues.patch.gz |patch --batch -s --fuzz=0 -p1 -d "$tree/$mm"
    fi
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$tmp/$name"
done
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$tmp/plugin.json"
bash ../restore-counts/requests.sh "$panel" >"$tmp/in"
(cd "$tmp";sha256sum plugin.json in)|cmp - <(tail -2 ../warp-projections/binaries.sha256)
verify
for run in tile1 base1 queues1 queues2 base2;do
    if [[ $run == queues2 ]];then
        bash "$tree/$mm/check-experts.sh" "$model" "$layout"
    fi
    scope "$tmp/${run%?}" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" --raw-logits \
        <"$tmp/in" 2>"$tmp/run.log" |sha256sum |cmp - "$run.sha"
    echo "$run"
    awk '/ at /{print $4}' "$tmp/run.log" |jq -sc -f ../warp-projections/timing.jq
done
verify
