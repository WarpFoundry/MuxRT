#!/usr/bin/env bash
# Verify a mixed layout against the pinned source and independently read rows.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected CHECKPOINT LAYOUT' >&2; exit 2; }
root=$(realpath -e "$1")
plan=$(realpath -e "$2")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
manifest=replays/evidence/graph-checkpoint/qwen4-fp4-local/input.sha256
bash "$(dirname "$manifest")/verify-input.sh" "$root"
jq -r '.sha256|to_entries[]|[.value,.key]|join("  ")' "$plan" | LC_ALL=C sort >"$tmp/plan"
grep -E '  (config.json|model.safetensors.index.json|model-.*\.safetensors)$' "$manifest" |
    LC_ALL=C sort | diff - "$tmp/plan"

"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include \
    extensions/mixed-moe/check.cpp -o "$tmp/check"
cat >"$tmp/rows" <<'ROWS'
lm_head.weight 248319
model.language_model.layers.0.linear_attn.in_proj_qkv.weight 8191
model.language_model.layers.39.self_attn.q_proj.weight 0
model.language_model.layers.0.mlp.experts.0.down_proj.weight 2047
model.language_model.layers.39.mlp.experts.255.gate_proj.weight 511
model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight 0
model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_127.weight 1250027
ROWS
"$tmp/check" "$root" "$plan" <"$tmp/rows" >"$tmp/actual"
"$tmp/check" "$root" <"$tmp/rows" >"$tmp/native"
cmp "$tmp/native" "$tmp/actual"
# Recover absolute offsets from the shard headers alone, ignoring the plan.
while read -r name row; do
    base=${name%.weight}
    fields=("$name" "$base.weight_scale")
    case "$base" in
        *.experts.*) fields+=("$base.weight_scale_2" "$base.input_scale") ;;
        *.shard_*) fields+=("${base%.shard_*}.weight_scale_2") ;;
    esac
    for key in "${fields[@]}"; do
        part=$(jq -er --arg k "$key" '.weight_map[$k]' "$root/model.safetensors.index.json")
        path="$root/$part"
        length=$(od -An -tu8 -N8 "$path")
        read -r start bytes < <(dd if="$path" bs=1M skip=8 count="$((length))" iflag=skip_bytes,count_bytes status=none |
            jq -r --arg k "$key" --argjson row "$row" '.[$k] |
              (.data_offsets[1]-.data_offsets[0]) as $n |
              if (.shape|length)==2 then ($n/.shape[0]) as $width |
                [.data_offsets[0]+$width*$row,$width] else [.data_offsets[0],$n] end | @tsv')
        dd if="$path" bs=1M skip="$((8+length+start))" count="$bytes" iflag=skip_bytes,count_bytes status=none
    done
done <"$tmp/rows" >"$tmp/expected"
cmp "$tmp/actual" "$tmp/expected"
echo "Matched $(wc -c <"$tmp/actual") original bytes"
# Swap same-shape scales without touching the source files.
jq -c '.tensors["model.language_model.layers.0.mlp.experts.0.down_proj.weight"].block_scale =
       "model.language_model.layers.0.mlp.experts.1.down_proj.weight_scale"' "$plan" >"$tmp/bad"
if "$tmp/check" "$root" "$tmp/bad" </dev/null 2>"$tmp/error"; then
    echo 'accepted a mismatched block scale' >&2
    exit 1
fi
grep -F 'inconsistent mixed layout: model.language_model.layers.0.mlp.experts.0.down_proj.weight' "$tmp/error"
echo 'Rejected mismatched block scale'

# Missing calibration and a changed quantization type can agree across all
# metadata. Exercise the native loader on standalone tiny shards as well.
fixture="$tmp/fixture"
mkdir "$fixture"
fixture_case(){
    local rule="model.language_model.layers.0.mlp.$1" encoding=$2 with_input=$3
    local base="$rule.0.gate_proj" header
    jq -nc --arg k "$rule" --arg algo "$encoding" \
        '{quantization_config:{quantized_layers:{($k):{group_size:16,quant_algo:$algo}}}}' >"$fixture/config.json"
    header=$(jq -nc --arg b "$base" --argjson input "$with_input" '{
        ($b+".weight"):{dtype:"U8",shape:[1,8],data_offsets:[0,8]},
        ($b+".weight_scale"):{dtype:"F8_E4M3",shape:[1,1],data_offsets:[8,9]},
        ($b+".weight_scale_2"):{dtype:"F32",shape:[],data_offsets:[9,13]}
    } + if $input then {($b+".input_scale"):{dtype:"F32",shape:[],data_offsets:[13,17]}} else {} end')
    jq '{weight_map:map_values("test.safetensors")}' <<<"$header" >"$fixture/model.safetensors.index.json"
    {
        local length=${#header}
        for ((i=0;i<8;++i)); do
            printf '%b' "$(printf '\\%03o' "$(( (length >> (8*i)) & 255 ))")"
        done
        printf '%s' "$header"
        head -c9 /dev/zero
        printf '\000\000\200\077'
        if [[ $with_input == true ]]; then printf '\000\000\200\077'; fi
    } >"$fixture/test.safetensors"
}
fixture_case experts W4A16_NVFP4 true
"$tmp/check" "$fixture" </dev/null
for args in 'W4A16_NVFP4 false' 'NVFP4 true'; do
    read -r algo required <<<"$args"
    fixture_case experts "$algo" "$required"
    if "$tmp/check" "$fixture" </dev/null 2>"$tmp/error"; then
        echo "accepted invalid expert $args" >&2
        exit 1
    fi
    grep -F 'inconsistent mixed layout: model.language_model.layers.0.mlp.experts.0.gate_proj' "$tmp/error"
done
