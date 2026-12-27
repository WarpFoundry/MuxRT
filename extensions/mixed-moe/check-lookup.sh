#!/usr/bin/env bash
# Independent scalar reference for the pinned 2-gram and 3-gram tables.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected CHECKPOINT LAYOUT' >&2; exit 2; }
root=$(realpath -e "$1")
plan=$(realpath -e "$2")
cd "$(dirname "$0")/../.."
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include \
    extensions/mixed-moe/check-lookup.cpp -o "$tmp/lookup"
"$tmp/lookup" "$root" "$plan" "$tmp/rows" >"$tmp/result"
# Original reader output, packed weights followed by scales.
[[ $(sha256sum <"$tmp/rows" | cut -d" " -f1) == 3b71066c3b1057e7f7b827c618cbf15647b686ca34f94b096219c40fc30f9248 ]]
tensor() {
    local key file count begin bytes
    key=model.language_model.layers.1.ple.ple_embedding.$1
    file="$root/$(jq -er --arg k "$key" '.weight_map[$k]' "$root/model.safetensors.index.json")"
    count=$(od -An -tu8 -N8 "$file")
    read -r begin bytes < <(dd if="$file" bs=1M skip=8 count="$((count))" iflag=skip_bytes,count_bytes status=none |
        jq -r --arg k "$key" '.[$k].data_offsets|[.[0],.[1]-.[0]]|@tsv')
    od -An -v -tu8 -j "$((8+count+begin))" -N "$bytes" "$file" | xargs -n1
}
mapfile -t factor < <(tensor layer_multipliers)
mapfile -t size < <(tensor ngram_heads_vocab_sizes)
mapfile -t offset < <(tensor ngram_heads_offsets)
mapfile -t ids < <(jq -r '.ids[]' "$tmp/result")
[[ ${#ids[@]} == 512 && ${#size[@]} == 16 && ${#offset[@]} == 16 && ${#factor[@]} == 3 ]]
for ((t=0; t<512; ++t)); do
    for ((h=0; h<16; ++h)); do
        hash=0
        for ((i=0; i<=1+h/8; ++i)); do
            id=248044
            if ((t>=i && (i!=2 || ids[t-1]!=248044))); then id=${ids[t-i]}; fi
            hash=$((hash ^ (id*factor[i])))
        done
        echo "$((offset[h]+hash%size[h]))"
    done
done >"$tmp/expected"
jq -r '.indices[]' "$tmp/result" | cmp - "$tmp/expected"
jq 'del(.indices,.ids) + {rows:(.indices|length)}' "$tmp/result"
