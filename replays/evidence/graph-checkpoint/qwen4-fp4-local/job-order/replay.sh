#!/usr/bin/env bash
# Full-vocabulary order regression on the pinned RTX 5060 Ti setup.
set -euo pipefail
[[ $# == 3 ]] || { echo "expected MODEL LAYOUT DEVELOPMENT.json" >&2; exit 2; }
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")/../../../../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
z=$e/job-order
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader|sed -n 1p)
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){
    bash "$e/verify-input.sh" "$q" |cmp - "$e/first-mix/verified.txt"
    [[ $(sha256sum <"$layout"|cut -d' ' -f1) == fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb ]]
}
verify
jq -e --slurpfile labels "$e/routed-batches/questions-tokens.json" '(.rows|map(.id))==($labels[0].rows|map(first))' "$panel" >/dev/null
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
gzip -dc "$e/input-cache/inputs1.jsonl.gz" |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
jq --slurpfile plan "$e/pinned-preload/plan.json" '.source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256)) | .compute_mode="uniform-matrix"' "$mm/plugin.json" >"$g/plugin.json"
(cd "$g";sha256sum plugin.json input speed) |cmp - <(sed -n '2,4p' "$e/mapped-promotion/native.sha256")
cat "$g/speed" "$g/input" >"$g/cases"
compile(){
    "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 --default-stream per-thread -DMUXRT_UNIFORM_MATRIX -DMUXRT_EXPERIMENTAL_MATRIX \
        -gencode arch=compute_120a,code=sm_120a -Isrc/platform/native/include \
        -Isrc/plugins/devices/cuda/native/include -Isrc/plugins/llm/execution/native/include \
        "$1/stream.cu" -o "$g/$2"
    strip --strip-debug "$g/$2"
}
run(){
    scope "$g/$1" "$q" "$layout" --execution "$g/plugin.json" "$gpu" --raw-logits <"$g/cases" >"$g/$1.bin" 2>"$g/$1.log"
    [[ $(stat -c %s "$g/$1.bin") == $((1104*248320*4)) ]]
}
compile "$mm" control
run control
cp -r "$mm" "$g/trial"
patch --fuzz=0 -s -d "$g/trial" -p1 <"$z/reverse.patch"
compile "$g/trial" trialbin
run trialbin
verify
g++ -O2 -std=c++17 -Wall -Wextra -Werror "$z/ranks.cpp" -o "$g/ranks"
gzip -dc "$e/mapped-promotion/native.jsonl.gz" |
    jq -rs --slurpfile labels "$e/routed-batches/questions-tokens.json" '
        [(.[:45][]|.token_ids[]|[.,0]),
         (range(384) as $i|[.[$i+87].token_ids[0],$labels[0].rows[$i][1]])][]|@tsv' >"$g/labels"
"$g/ranks" "$g/control.bin" <"$g/labels" >"$g/ranks.jsonl"
cmp "$g/control.bin" "$g/trialbin.bin"
(cd "$g";sha256sum control.bin trialbin.bin) >"$g/scores.sha256"
grep '^order ' "$g/trialbin.log" >"$g/movement.txt"
for name in ranks.jsonl movement.txt scores.sha256; do
    cmp "$g/$name" "$z/$name"
done
bash "$z/check.sh"
cat "$z/summary.json"
