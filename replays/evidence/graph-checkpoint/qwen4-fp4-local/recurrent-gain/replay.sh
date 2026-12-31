#!/usr/bin/env bash
set -euo pipefail
trial=recurrent-gain
if [[ ${1:-} == --causal-carry ]];then trial=causal-carry;shift;fi
[[ $# == 4 ]] || { echo 'expected [--causal-carry] MODEL LAYOUT DEVELOPMENT.json NEW_OUTPUT_DIR' >&2;exit 2; }
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
out=$(realpath -m "$4")
mkdir "$out"
cd "$(dirname "$0")/../../../../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
h=$e/$trial
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader |sed -n 1p)
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){
    bash "$e/verify-input.sh" "$q"|cmp - "$e/first-mix/verified.txt"
    [[ $(sha256sum <"$layout"|cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
}
verify
cp -r "$mm" "$g/native"
gzip -dc "$h/trial.patch.gz" |patch -s -d "$g/native" -p1 --fuzz=0
gzip -dc "$e/input-cache/inputs1.jsonl.gz" |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
jq --slurpfile plan "$e/pinned-preload/plan.json" '.source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256)) | .compute_mode="uniform-matrix"' "$mm/plugin.json" >"$g/plugin.json"
(cd "$g";sha256sum plugin.json speed) |cmp - <(sed -n '2p;4p' "$e/mapped-promotion/native.sha256")

compile(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
        -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
        -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
        "$1/stream.cu" -o "$g/$2"
    strip --strip-debug "$g/$2"
}

compile "$g/native" native.bin
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
bash "$e/matrix-history/inputs.sh" >"$g/requests"
(cd "$g";sha256sum plugin.json input speed requests)|cmp - <(tail -4 "$e/mapped-promotion/native.sha256")
cat "$g"/{speed,requests,input} >"$g/all"
scope "$g/native.bin" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/all" |gzip -n >"$out/stream.jsonl.gz"
verify
bash "$e/recurrent-gain/score.sh" "$out/stream.jsonl.gz" >"$out/score.json"
strip_time(){ gzip -dc "$1/stream.jsonl.gz"|jq -cS 'del(.ms,.elapsed_ms)'; }
strip_time "$out"|cmp - <(strip_time "$h")
