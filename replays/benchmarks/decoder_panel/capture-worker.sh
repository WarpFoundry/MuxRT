#!/usr/bin/env bash
# Offline accuracy screen. Only use trusted checkpoints and worker binaries.
set -euo pipefail
[[ $# == 6 ]] || { echo 'expected HOST WORKER CHECKPOINT MANIFEST PANEL NEW_CAPTURE' >&2; exit 2; }
host=$(realpath -e "$1")
worker=$(realpath -e "$2")
source_dir=$(realpath -e "$3")
manifest=$(realpath -e "$4")
panel=$(realpath -e "$5")
output=$6
[[ -x $host && -x $worker && ! -e $output && ! -L $output ]] || exit 2
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
digest() { sha256sum <"$1" | cut -d' ' -f1; }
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
# Replace only the temporary directory entry, even for linked installations.
cp "$worker" "$work/candidate"
mv -T "$work/candidate" "$pkg/worker"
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
( set -C; cat "$work/verified" >"$output" )
