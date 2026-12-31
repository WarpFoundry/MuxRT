#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
c++ -std=c++17 -Wall -Wextra -O2 check-repeat.cpp -o "$tmp/compare"
cd "$tmp"
printf '{"input_ids":[%s],"max_new_tokens":1}\n' 0 1 0 >requests
# Little-endian FP32 on the native CUDA test host. Both unique inputs
# have one winning token. Only the repeated first row is compared.
printf '\000\000\000\000\000\000\200\077' >a
printf '\000\000\200\077\000\000\000\000' >b
cat a b a | ./compare requests 2 >out
jq -es 'map([.first,.pick,.changed_scores])==[[0,1,0],[1,0,0],[0,1,0]]' out >/dev/null
expect(){
    local code=$1 result=0
    ./compare requests 2 >out 2>err || result=$?
    [[ $code == "$result" ]]
}
# Change only the losing score, leaving the winning token unchanged.
printf '\000\000\000\077\000\000\200\077' >changed
cat a b changed |expect 1
jq -es '.[2].pick==1 and .[2].changed_scores==1' out >/dev/null
cat a b |expect 2
cat a b a b |expect 2
printf '\000\000\300\177\000\000\200\077' >nan
cat a b nan |expect 2
sed -i 's/\[1\]/[2]/' requests
cat a b a |expect 2
