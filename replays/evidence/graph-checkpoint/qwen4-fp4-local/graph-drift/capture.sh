#!/usr/bin/env bash
# Generate two standalone BF16 traces with identical input histories.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected MODEL LAYOUT NEW_OUTPUT_DIRECTORY' >&2; exit 2; }
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
out=$(realpath -m "$3")
mkdir "$out"
cd "$(dirname "$0")/../../../../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
z=$e/graph-drift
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

gzip -dc "$e/mapped-promotion/native.jsonl.gz" |jq -sc --slurpfile speed "$g/speed" '
  . as $base |range(3) as $i|$speed[$i]+{continuation:$base[$i].token_ids[:15]}' >"$g/request"
cp -r "$mm" "$g/control"
cp -r "$mm" "$g/shared"
for change in both restore-attention;do
    gzip -dc "$e/merge-policy/$change.patch.gz" |patch -s -d "$g/shared" -p1 --fuzz=0
done
for name in control shared;do
    # The MLP-only variant renames the attention launch in patch context.
    launch=inject
    if [[ $name == shared ]];then launch=inject_attention;fi
    gzip -dc "$z/capture.patch.gz" |sed "s/inject<<<dim3(32,n-skip)/$launch<<<dim3(32,n-skip)/" |patch -s -d "$g/$name" -p1 --fuzz=0
    compile "$g/$name" "$name.bin"
    scope env MUXRT_RESIDUALS="$g/$name.trace" "$g/$name.bin" "$q" "$layout" --execution "$g/plugin.json" "$gpu" \
        <"$g/request" >"$g/$name.out" 2>"$g/$name.log"
    jq -es 'length==3 and all(.[]; .error==null and (.token_ids|length)==16)' "$g/$name.out"
    jq -sc 'map([.token_ids,.logits])' "$g/$name.out" |cmp - "$z/$name.json"
done
verify
gzip -dc "$e/mapped-promotion/native.jsonl.gz" |jq -s '.[0:3]|map([.token_ids,.logits])' |
    cmp - <(jq -s 'map([.token_ids,.logits])' "$g/control.out")
(cd "$g"; sha256sum --strict -c "$OLDPWD/$z/files.sha256")
cp "$e/pinned-preload/plan.json" "$out/plan.json"
cp "$g/"{request,control.trace,shared.trace} "$out/"
