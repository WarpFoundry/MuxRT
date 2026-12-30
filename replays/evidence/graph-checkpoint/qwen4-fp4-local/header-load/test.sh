#!/usr/bin/env bash
# Negative controls for the metadata reader. No model or GPU required.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -Isrc/platform/native/include \
    tests/fixtures/execution_plan/safetensors.cpp -o "$tmp/read"
fixture(){
    local raw=$1 size
    size=$(( (${#raw}+7)/8*8 ))
    ((size<256))
    printf "\\$(printf '%03o' "$size")\0\0\0\0\0\0\0%-*s" "$size" "$raw" >"$tmp/data"
    head -c 8 /dev/zero >>"$tmp/data"
}
reject(){
    fixture "$1"
    if "$tmp/read" "$tmp/data" >"$tmp/log" 2>&1;then echo 'accepted invalid header' >&2;exit 1;fi
    grep -Fq "$2" "$tmp/log"
}
item='"weight":{"dtype":"F16","shape":[2,2],"data_offsets":[0,8]}'
fixture "{${item},\"__metadata__\":{\"x\":[{\"a\":1},{\"a\":2}]}}"
"$tmp/read" "$tmp/data" | grep -Eq '^[0-9]+ 8 0 8$'
duplicate='duplicate SafeTensors key'
reject "{${item},${item}}" "$duplicate"
reject "{${item},\"we\\u0069ght\":{}}" "$duplicate"
reject '{"weight":{"dtype":"U8","dtype":"F16","shape":[2,2],"data_offsets":[0,8]}}' "$duplicate"
reject "{${item},\"__metadata__\":{\"x\":[{\"a\":1,\"a\":2}]}}" "$duplicate"
reject "{${item},}" 'invalid SafeTensors JSON'
reject "{${item},\"other\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[7,8]}}" 'overlapping'
reject '{"weight":{"dtype":"F16","shape":[2,1],"data_offsets":[0,4]}}' 'trailing'
reject '{"weight":{"dtype":"F16","shape":[2,1],"data_offsets":[0,8]}}' 'invalid tensor size'
reject "{${item}" "invalid SafeTensors JSON"
fixture "{${item}}"
truncate -s 16 "$tmp/data"
if "$tmp/read" "$tmp/data" >"$tmp/log" 2>&1;then exit 1;fi
grep -Fq "invalid SafeTensors header" "$tmp/log"
echo 'SafeTensors reader checks passed'
