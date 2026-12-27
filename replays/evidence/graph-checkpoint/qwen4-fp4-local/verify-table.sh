#!/usr/bin/env bash
# Compare every original packed lookup row against the prepared Flare payload.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected CHECKPOINT LAYOUT CORE_DIRECTORY' >&2; exit 2; }
root=$1 plan=$2 core=$3
prefix=model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_
for kind in scales weights;do
    file=$core/weights/engram-0-$kind.safetensors
    columns=64 suffix=weight dtype=U8
    if [[ $kind == scales ]];then columns=8 suffix=weight_scale dtype=F8_E4M3;fi
    size=$((1250028*columns))
    n=$(od -An -N8 -tu8 "$file")
    [[ $n -eq 4088 && $(stat -c%s "$file") == $((4096+128*size)) ]]
    dd if="$file" bs=1 skip=8 count=4088 status=none | jq -e --argjson payload "$((128*size))" \
        '."flare.payload"=={dtype:"U8",shape:[$payload],data_offsets:[0,$payload]}' >/dev/null
    count=0
    while read -r i shard offset;do
        [[ $i == "$count" && $shard =~ ^model-[0-9]{5}-of-00009\.safetensors$ && $offset =~ ^[0-9]+$ ]]
        cmp -n "$size" -i "$((4096+i*size)):$offset" "$file" "$root/$shard"
        count=$((count+1))
    done < <(jq -r --arg p "$prefix" --arg suffix "$suffix" --arg dtype "$dtype" --argjson width "$columns" '
        range(128) as $i|.tensors[$p+($i|tostring)+"."+$suffix]|
        select(.dtype==$dtype and .shape==[1250028,$width] and .bytes==1250028*$width)|
        [$i,.shard,.offset]|@tsv' "$plan")
    [[ $count == 128 ]]
    echo "$kind: $count shards, $((count*size)) matching bytes"
done
# Frontend assets are U8 tensors in the primary SafeTensors container.
model=$core/model.safetensors
n=$(od -An -N8 -tu8 "$model")
[[ $n -gt 0 && $n -lt 1048576 ]]
for asset in tokenizer chat-template;do
    read -r start end < <(dd if="$model" bs=1 skip=8 count="$n" status=none |
        jq -r --arg key "frontend.$asset" '.[$key] |select(.dtype=="U8")|.data_offsets|@tsv')
    [[ $start =~ ^[0-9]+$ && $end =~ ^[0-9]+$ && $end -gt $start && $end -le $(( $(stat -c%s "$model") - n - 8 )) ]]
    payload() { dd if="$model" iflag=skip_bytes,count_bytes skip=$((8+n+start)) count=$((end-start)) bs=1M status=none; }
    if [[ $asset == tokenizer ]];then
        payload | cmp - "$root/tokenizer-compat/tokenizer.json"
        echo "tokenizer: identical bytes"
    else
        # This deployment adds cache markers and removes generation markers.
        payload | sed 's/{%- mark -%}//g' |
            cmp - <(sed 's/{%- \(end\)\?generation -%}//g' "$root/tokenizer-compat/chat_template.jinja")
        echo "template: identical after removing mark and generation annotations"
    fi
done
