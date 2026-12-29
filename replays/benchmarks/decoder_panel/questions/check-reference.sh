#!/usr/bin/env bash
# A sampled response may coincidentally match argmax. Check the service first.
set -euo pipefail
[[ $# == 2 ]] || { echo 'expected PORT MODEL' >&2;exit 2; }
port=$1 model=$2
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 && -n $model ]]
get() { curl -q --noproxy '*' --max-time 10 --fail -sS "http://127.0.0.1:$port/$1"; }
here=$(dirname "$(realpath -e "$0")")
models=$(get v1/models)
get metrics | jq -Rsc --arg model "$model" --argjson models "$models" \
    '{model:$model,models:$models,metrics:.}' | jq -ecS -f "$here/reference.jq"
