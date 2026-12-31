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
verify(){ bash ../verify-input.sh "$model" |cmp - ../first-mix/verified.txt; }
for name in control wide;do
    rev=305885e226ba42a0ae6d4a0391a6141cebd2abbb
    if [[ $name == wide ]];then rev=37766d024ba8f6c8f22c1f2c774ad945fef16050;fi
    tree=$tmp/$name-src
    mkdir "$tree"
    git -C "$root" archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include |tar -x -C "$tree"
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
for run in wide1 control1 control2 wide2;do
    "$tmp/${run%?}" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" \
        <"$tmp/in" >"$tmp/$run.jsonl"
    jq -c 'del(.ms,.elapsed_ms)' "$tmp/$run.jsonl"|cmp - \
        <(gzip -dc ../expert-retention/base.jsonl.gz|jq -c 'del(.ms,.elapsed_ms)')
done
verify
cat "$tmp/"{control,wide}{1,2}.jsonl |jq -es -f paired.jq
bash "$tree/$mm/check-experts.sh" "$model" "$layout"
bash ../warp-projections/probe.sh "$model" "$layout" "$panel" "$tmp/wide"
