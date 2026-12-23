#!/usr/bin/env bash
# Exercise both score modes without a device or checkpoint.
set -euo pipefail
cd "$(dirname "$0")"
fixture=$(jq -cn '
  [16,128,512,513,1009 | . as $n |
   {token_ids:[range(16)],token_logprobs:[range(16)|-.]} as $full |
   {ok:$full},
   (1,8 | . as $count | {partial:($full|.position=$n+$count-1|
        .token_ids=.token_ids[:$count]|.token_logprobs=.token_logprobs[:$count])}),
   {ok:$full}]')
validate() {
    jq -e --arg model fixture --arg worker fake --argjson scored "$1" -f resume.jq >/dev/null
}
validate true <<<"$fixture"
jq 'walk(if type=="object" then del(.token_logprobs) else . end)' <<<"$fixture" | validate false
for change in '.[1].partial.position+=1' '.[2].partial.token_ids[2]+=1' \
    '.[3].ok.token_ids[15]=-1' '.[6].partial.token_logprobs[7]=-99' \
    '.[12].ok.token_logprobs=null' '.[16].ok.token_ids=null' '.[0:-1]'; do
    broken=$(jq -c "$change" <<<"$fixture")
    if validate true <<<"$broken" 2>/dev/null; then
        echo "unexpected success after $change" >&2
        exit 1
    fi
done
