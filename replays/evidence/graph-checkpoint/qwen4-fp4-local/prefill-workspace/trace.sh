#!/usr/bin/env bash
# Fresh native traces, independent of the installed service benchmark.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT DEVELOPMENT.json' >&2;exit 2; }
model=$(realpath -e "$1")
layout=$(realpath -e "$2")
questions=$(realpath -e "$3")
cd "$(dirname "$0")"
root=$(git rev-parse --show-toplevel)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_CACHE="$tmp/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt
bash ../restore-counts/requests.sh "$questions" >"$tmp/in"
sha256sum <"$tmp/in"|cmp - ../restore-counts/requests.sha256
jq ".input_ids|length" "$tmp/in"|cmp - lengths.txt
c++ -O2 -shared -fPIC -I"$CUDA_HOME/include" -I"$CUPTI_ROOT/include" \
    "$root/replays/benchmarks/native_stock/kernel_trace.cpp" "$CUPTI_ROOT/lib/libcupti.so.13" \
    -Wl,-rpath,"$CUPTI_ROOT/lib" -o "$tmp/k.so"
mm=extensions/mixed-moe
for name in baseline wide;do
    rev=0099d088688edb673a1ba102a621c3a26ac2fcba
    if [[ $name == wide ]];then rev=e123b8247108c19d3b260b67fb57f2888ec60283;fi
    tree=$tmp/$name-src
    mkdir "$tree" "$tmp/$name-trace"
    git -C "$root" archive "$rev" "$mm" src/platform/native/include src/plugins/devices/cuda/native/include \
        src/plugins/llm/execution/native/include |tar -x -C "$tree"
    sed -i '/auto begin=Clock::now();/a\        result["begin"]=std::chrono::duration_cast<std::chrono::nanoseconds>(begin.time_since_epoch()).count();' "$tree/$mm/stream.cu"
    jq --slurpfile plan ../input-cache/inputs.json '
        .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))
    ' "$tree/$mm/plugin.json" >"$tmp/plugin.json"
    (cd "$tmp";sha256sum plugin.json in)|cmp - <(tail -2 ../warp-projections/binaries.sha256)
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
        -I"$tree/src/platform/native/include" -I"$tree/src/plugins/devices/cuda/native/include" \
        -I"$tree/src/plugins/llm/execution/native/include" "$tree/$mm/stream.cu" -o "$tmp/$name"
    CUDA_INJECTION64_PATH="$tmp/k.so" MUXRT_TRACE_MEMORY=1 MUXRT_TRACE_DIR="$tmp/$name-trace" \
        "$tmp/$name" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" <"$tmp/in" >"$tmp/results"
    jq -c 'del(.begin,.ms,.elapsed_ms)' "$tmp/results"|cmp - \
        <(gzip -dc ../expert-retention/base.jsonl.gz|jq -c 'del(.ms,.elapsed_ms)')
    jq -sr --slurpfile req "$tmp/in" 'to_entries[]|[.value.begin,($req[.key].input_ids|length),
        (.value.token_ids|length),.value.host_restores.prefill]|@tsv' "$tmp/results" >"$tmp/times"
    LC_ALL=C sort -S 96M -T "$tmp" -k1,1n "$tmp/$name-trace/"*.tsv |awk -f activity.awk "$tmp/times" - |
        jq -R 'split(" ")|map(tonumber)' |jq -es --slurpfile req lengths.txt -f summary.jq
    rm "$tmp/$name-trace/"*.tsv
done
bash ../warp-projections/probe.sh "$model" "$layout" "$questions" "$tmp/wide"
bash ../terminal-queries/requests.sh >"$tmp/edges"
sha256sum <"$tmp/edges"|cmp - ../terminal-queries/requests.sha256
"$tmp/wide" "$model" "$layout" --execution "$tmp/plugin.json" "$gpu" --raw-logits <"$tmp/edges" |
    sha256sum|cmp - ../terminal-queries/control.sha
bash ../verify-input.sh "$model"|cmp - ../first-mix/verified.txt
