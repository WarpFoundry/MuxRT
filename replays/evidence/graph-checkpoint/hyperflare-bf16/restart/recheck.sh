#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?expected QUESTIONS}")
cd "$(dirname "$0")"
ref=../bundle-check/trial/paired/pt2/quality.json
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
status=0
../../../../benchmarks/decoder_panel/repeat-quality.sh "$questions" ../graphs/reloaded.json \
    clean-quality.json repeated-quality.json "$ref" >"$tmp/report" || status=$?
test "$status" = 1
cmp "$tmp/report" restart.json
jq -es '
    def local_choices: [.samples[]|[.id,.local,.local_logprob]];
    def peer_choices: [.samples[]|[.id,.peer]];
    length==5 and (map(local_choices)|unique|length)==1 and
    (.[1:]|map(peer_choices)|unique|length)==1
' "$ref" clean-quality.json repeated-quality.json nocost-quality.json quality.json >/dev/null
# In this capture each request has one separator launch between its last
# prefill and the next request. Only the standalone run has per-request counts.
awk '$1!=18 || ($4!="8x48x1" && $4!="16x48x1") {exit 1}
    NR==1 || $2==prev+2 {n++}
    NR>1 && $2!=prev+2 && $2!=prev+1 {exit 1}
    {cnt[n]++; grid[n]=$4; prev=$2}
    END{if(n!=384)exit 1;for(i=1;i<=n;i++)print cnt[i],grid[i]}' standalone.txt |
    jq -Rsc 'split("\n")[:-1]|map(split(" ")|{count:(.[0]|tonumber),grid:.[1]})' >"$tmp/grids"
jq -es '
  . as [$ref,$data,$g] |
  [$ref.samples,$data,$g] | transpose |
  if length!=384 or any(.[];.[0].id!=.[1].id or .[1].prefill_launches!=.[2].count)
    then error("misaligned probe") else . end |
  group_by([.[2].count,.[2].grid]) | map({launches:.[0][2].count,last_grid:.[0][2].grid,
    count:length,changed:map(select(.[0].peer!=.[1].token))|length,
    scores_changed:map(select(.[0].peer_logprob!=.[1].logprob))|length})
' "$ref" requests.json "$tmp/grids"
