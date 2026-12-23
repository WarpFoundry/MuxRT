#!/usr/bin/env bash
# Offline accuracy screen. Only use trusted checkpoints and worker binaries.
set -euo pipefail
bind=false
if [[ ${1:-} == --cuda ]]; then
    bind=true
    shift
fi
cuda_target() {
    nvidia-smi --query-gpu=uuid,name,compute_cap,driver_version,memory.total --format=csv,noheader,nounits |
        jq -Rse 'split("\n") | map(select(length>0)|split(", ")) |
            if length!=1 or (.[0]|length)!=5 or
               (.[0][0]|test("^GPU-[0-9a-fA-F-]+$")|not) or
               (.[0][2]|test("^[0-9]+[.][0-9]+$")|not)
            then error("expected one NVIDIA GPU") else .[0] end |
            {uuid:.[0],name:.[1],compute_capability:.[2],driver:.[3],memory_mib:(.[4]|tonumber)}'
}
[[ $# == 6 ]] || { echo 'expected [--cuda] HOST (WORKER|--installed) CHECKPOINT MANIFEST PANEL NEW_CAPTURE' >&2; exit 2; }
host=$(realpath -e "$1")
worker=$2
if [[ $worker != --installed ]]; then worker=$(realpath -e "$worker"); fi
source_dir=$(realpath -e "$3")
manifest=$(realpath -e "$4")
panel=$(realpath -e "$5")
output=$6
[[ -x $host && ( $worker == --installed || -x $worker ) && ! -e $output && ! -L $output ]] || exit 2
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
digest() { sha256sum <"$1" | cut -d' ' -f1; }
if "$bind"; then
    cuda_target >"$work/gpu"
    uuid=$(jq -er .uuid "$work/gpu")
    if [[ -v CUDA_VISIBLE_DEVICES && $CUDA_VISIBLE_DEVICES != "$uuid" ]]; then
        echo "cannot identify the selected CUDA device" >&2
        exit 2
    fi
    export CUDA_VISIBLE_DEVICES=$uuid
    host_sha=$(digest "$host")
fi
cp "$panel" "$work/panel"
cp "$manifest" "$work/manifest"
(
    cd "$source_dir"
    sha256sum --quiet --strict -c "$work/manifest"
    printf '%s\n' config.json tokenizer.json *.safetensors | LC_ALL=C sort >"$work/expected"
    cut -c67- "$work/manifest" | grep -v '^model\.safetensors\.index\.json$' | LC_ALL=C sort | cmp - "$work/expected"
)
tokenizer=$(digest "$source_dir/tokenizer.json")
jq -e --arg tokenizer "$tokenizer" '
    def id: type=="number" and .>=0 and .==floor;
    .tokenizer==$tokenizer and (.rows|type=="array" and length>0)
    and ([.rows[].id]|unique|length)==(.rows|length)
    and all(.rows[]; (.id|id) and (.tokens|type=="array" and length>0 and length<1024 and all(.[];id)))
' "$work/panel" >/dev/null
"$host" import "$source_dir" "$work/model" --context-tokens 1024 --max-sessions 1 >&2
pkg="$work/model/package"
if [[ $worker != --installed ]]; then
    # Replace only the temporary directory entry, even for linked installations.
    cp "$worker" "$work/candidate"
    mv -T "$work/candidate" "$pkg/worker"
fi
[[ -x $pkg/worker ]]
sha=$(digest "$pkg/worker")
model=$(jq -er .model "$pkg/muxrt_model.json")
jq -c --arg model "$model" '
    (.rows + (.rows|reverse)) | to_entries[] |
    {id:(.key|tostring),model:$model,task:"generate",input:{input_ids:.value.tokens,max_new_tokens:1,
        temperature:0,top_k:1,return_logprobs:true}}
' "$work/panel" | "$host" stream "$work/model/deploy.json" --reuse >"$work/live"
[[ $(digest "$pkg/worker") == "$sha" ]]
jq -ces --arg worker "$sha" --arg checkpoint "$(digest "$work/manifest")" \
    --arg panel "$(digest "$work/panel")" --slurpfile data "$work/panel" \
    -f "$(dirname "$0")/capture-worker.jq" "$work/live" >"$work/verified"
if "$bind"; then
    cuda_target | cmp - "$work/gpu"
    [[ $(digest "$host") == "$host_sha" ]]
    jq -ce --arg host "$host_sha" --slurpfile gpu "$work/gpu" '
        .target={host_sha256:$host, cuda:($gpu[0]|del(.uuid)), context:1024, sessions:1}
    ' "$work/verified" >"$work/bound"
    mv "$work/bound" "$work/verified"
fi
( set -C; cat "$work/verified" >"$output" )
