#!/usr/bin/env bash
# Connect only to the separately launched local reference.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PORT MODEL PANEL.json' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
port=$1 model=$2 panel=$3
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 && -n $model ]]
before=$(bash "$here/check-reference.sh" "$port" "$model")
results=$(mktemp)
trap 'unlink "$results"' EXIT
case $(sha256sum <"$panel"|cut -d' ' -f1) in
  1a25d9318aa43ba45b8bc264e18ffbe546ae7a385d31cafcac9d1b65de5e3775|ab3e4923a03042dbbf16e5277ff524b25309a1609759727f475ec18165a01dac) ;;
  *) echo 'unknown question panel' >&2;exit 2 ;;
esac
jq -c '.rows[]|{id,tokens}' "$panel" | while IFS= read -r row;do
    jq -c --arg model "$model" '{model:$model,prompt:.tokens,temperature:0,top_k:1,top_p:1,
        max_tokens:1,ignore_eos:true,stream:false,logprobs:1,return_tokens_as_token_ids:true}' <<<"$row" |
        curl -q --noproxy '*' --max-time 360 --fail-with-body -sS -H 'Content-Type: application/json' \
            --data-binary @- "http://127.0.0.1:$port/v1/completions" |
        jq -ec --argjson row "$row" -f "$here/flare-result.jq"
done >"$results"
after=$(bash "$here/check-reference.sh" "$port" "$model")
[[ $before == "$after" ]] || { echo 'reference profile or sampling counters changed' >&2;exit 1; }
printf '%s\n' "$after" >&2
cat "$results"
