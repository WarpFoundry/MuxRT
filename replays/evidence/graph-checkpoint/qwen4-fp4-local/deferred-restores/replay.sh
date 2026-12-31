#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo "expected MODEL LAYOUT DEVELOPMENT.json" >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
mm=extensions/mixed-moe
bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt
bash ../restore-counts/requests.sh "$panel" >"$tmp/in"
sha256sum <"$tmp/in" | cmp - ../restore-counts/requests.sha256
for name in base trial;do
    tree=$tmp/$name-src
    mkdir "$tree"
    git -C "$root" archive 27e5f79136105512c3516ddc51206e5676eb3666 "$mm" src/platform/native/include \
        src/plugins/devices/cuda/native/include src/plugins/llm/execution/native/include | tar -x -C "$tree"
    if [[ $name == trial ]]; then
        gzip -dc trial.patch.gz |patch -d "$tree/$mm" --batch --fuzz=0 -s -p1
    fi
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$tmp/$name"
done
jq --slurpfile plan ../input-cache/inputs.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
' "$tree/$mm/plugin.json" >"$tmp/plugin.json"
(cd "$tmp";sha256sum plugin.json in)|cmp - <(tail -2 ../warp-projections/binaries.sha256)
bash ../warp-projections/probe.sh "$model" "$layout" "$panel" "$tmp/trial"
for name in base1 trial1 trial2 base2;do
    "$tmp/${name%?}" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" \
        <"$tmp/in" >"$tmp/$name.jsonl"
done
cat "$tmp"/{base,trial}{1,2}.jsonl |jq -es --slurpfile control <(gzip -dc ../expert-retention/base.jsonl.gz) -f paired.jq
bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt
