#!/usr/bin/env bash
# Compare a current checkout to the frozen prototype without replaying patches.
set -euo pipefail
full=false
if [[ ${1:-} == --full-scores ]]; then full=true; shift; fi
[[ $# == 3 ]] || { echo "expected [--full-scores] MODEL LAYOUT DEVELOPMENT.json" >&2; exit 2; }
q=$(realpath -e "$1")
layout=$(realpath -e "$2")
panel=$(realpath -e "$3")
cd "$(dirname "$0")/../.."
mm=extensions/mixed-moe
e=replays/evidence/graph-checkpoint/qwen4-fp4-local
z=$e/routed-activation
g=$(mktemp -d)
trap 'find "$g" -depth -delete' EXIT
export MUXRT_CACHE="$g/cache" MUXRT_MODEL_PLUGINS="$g/plugins"
gpu=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | sed -n 1p)
scope(){ systemd-run --user --scope --quiet -p MemoryMax=20G -p MemorySwapMax=0 "$@"; }
verify(){ bash "$e/verify-input.sh" "$q" |cmp - "$e/first-mix/verified.txt"; }
verify
bash "$mm/build.sh" --experimental-matrix "$g/plugins" "$e/pinned-preload/plan.json"
bash "$mm/check-plan.sh" "$g/plugins" "$q"
cp "$g/plugins/mixed-moe/plugin.json" "$g/plugin.json"
jq -e '.compute_mode=="experimental-matrix"' "$g/plugin.json" >/dev/null
mkdir "$g/frozen"
jq 'del(.compute_mode)' "$g/plugin.json" >"$g/frozen/plugin.json"
jq '.execution.routing.prefill_activation="nvfp4_except_last_layer"' "$g/plugin.json" >"$g/a4.json"
if "$g/plugins/mixed-moe/worker" --inspect "$q" "$g/a4.json" >"$g/a4.out" 2>"$g/a4.err"; then
    echo "matrix worker accepted an A4 plan" >&2
    exit 1
fi
grep -Fq "matrix mode requires BF16 expert activations" "$g/a4.err"
jq -ec '.rows[]|{input_ids:.tokens,max_new_tokens:1,step:512}' "$panel" >"$g/input"
gzip -dc "$e/input-cache/inputs1.jsonl.gz" |jq -c '{input_ids:.prompt,max_new_tokens:16,step:512}' >"$g/speed"
(cd "$g";sha256sum input; (cd frozen; sha256sum plugin.json); sha256sum speed)|cmp - "$e/joint-tiles/inputs.sha256"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -DMUXRT_EXPERIMENTAL_MATRIX -std=c++17 -O3 \
    --default-stream per-thread -gencode arch=compute_120a,code=sm_120a \
    -Isrc/platform/native/include -Isrc/plugins/devices/cuda/native/include \
    -Isrc/plugins/llm/execution/native/include "$mm/stream.cu" -o "$g/stream"
compare(){
    scope "$g/stream" "$q" "$layout" --execution "$g/plugin.json" "$gpu" <"$g/$1" >"$g/result"
    gzip -dc "$z/$2.jsonl.gz" |jq -cS 'del(.ms,.elapsed_ms)' >"$g/reference"
    jq -cS 'del(.ms,.elapsed_ms)' "$g/result" |cmp - "$g/reference"
    echo "$2 matched $(wc -l < "$g/result") requests"
}
compare input candidate
compare speed speed1
if $full; then
    # Hash all 384 FP32 vocabulary rows in order without storing the scores.
    scope "$g/stream" "$q" "$layout" --execution "$g/plugin.json" "$gpu" --raw-logits <"$g/input" |
        sha256sum |cmp - "$e/sequence-schedule/development.sha256"
    echo "Full development vocabulary matched"
fi
verify
