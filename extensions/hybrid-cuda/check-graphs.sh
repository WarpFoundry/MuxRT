#!/usr/bin/env bash
# Check the graph ABI against a reference native service recording.
set -euo pipefail
host=$(realpath -e "${1:?host}")
pt=${2:?compiled Torch Export directory}
onnx=${3:?compiled ONNX directory}
panel=${4:?prompt panel}
baseline=${5:?native ID recording}
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
for file in config.json model.safetensors tokenizer.json; do
    cmp "$pt/$file" "$onnx/$file"
done
jq -e '.model_type=="muxrt_blocks_v1" and ([.blocks[].kind]|unique)==["delta","gqa"]' "$pt/config.json" >/dev/null
check() {
    local name target=$work/$1
    "$host" import "$2" "$target" --context-tokens 1024 >&2
    name=$(jq -er .model "$target/package/muxrt_model.json")
    jq -c --arg model "$name" '
      .samples|to_entries[]|{id:(.key|tostring),model:$model,task:"generate",
        input:{input_ids:.value.prompt,max_new_tokens:16}}' "$panel" |
        PATH=$(dirname "$host") "$host" run "$target/deploy.json" > "$target/results"
    jq -es --slurpfile old "$baseline" --arg sha "$(sha256sum "$panel" | cut -d' ' -f1)" '
       length==30 and $old[0].reference_sha256==$sha and
       all(to_entries[]; .value.id==(.key|tostring) and (.value.ok.token_ids|length)==16) and
       [.[].ok.token_ids]==[$old[0].samples[].ids]' "$target/results"
}
check pt "$pt"
check onnx "$onnx"
# The runtime must reject malformed plans before CUDA execution.
mkdir "$work/invalid"
ln -s "$(realpath "$pt/model.safetensors")" "$work/invalid/model.safetensors"
ln -s "$(realpath "$pt/tokenizer.json")" "$work/invalid/tokenizer.json"
for change in '.blocks[0].up=.blocks[0].gate' '.blocks[0].kind="unknown"' \
              '.blocks[0].unexpected="x"' '.dimensions.hidden_size+=16' \
              '.dimensions.linear_num_key_heads=2 | .dimensions.linear_num_value_heads=3' \
              '.dimensions.linear_num_key_heads=0'; do
    jq "$change" "$pt/config.json" > "$work/invalid/config.json"
    if "$host" import "$work/invalid" "$work/rejected" --context-tokens 1024 2>"$work/error"; then
        echo "accepted malformed graph: $change" >&2
        exit 1
    fi
    grep -q 'model plugin rejected checkpoint' "$work/error"
done
