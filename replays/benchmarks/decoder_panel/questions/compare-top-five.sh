#!/usr/bin/env bash
# Compare the two raw rankings, independently of the token Flare sampled.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected PANEL.json FLARE_PROBE.jsonl MUXRT_RANKED.jsonl' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
jq -c 'del(.top)' "$3" >"$tmp/plain"
bash "$here/summarize-flare-probe.sh" "$1" "$2" "$tmp/plain" >"$tmp/summary"
jq -ne --slurpfile panel "$1" --slurpfile flare "$2" --slurpfile mux "$3" \
    --slurpfile ref "$tmp/summary" --arg ranks "$(sha256sum <"$3"|cut -d' ' -f1)" '
def verified:
    if type!="array" or length!=5 or (map(.token_id)|unique|length)!=5 or
       any(.[]; (.token_id|type!="number" or floor!=. or .<0 or .>=248320) or
                (.logprob|type!="number" or (isfinite|not) or .>0)) or
       .!=sort_by(-.logprob,.token_id)
    then error("invalid top five") else . end;
def histogram:
    . as $xs | [range(6) as $i | [$xs[]|select(.==$i)]|length];
def describe:
    {count:length, same_winner:map(select(.same))|length,
     shared_tokens:map(.overlap)|histogram,
     flare_winner_in_muxrt:map(.rank)|histogram,
     muxrt_winner_in_flare:map(.reverse)|histogram,
     muxrt_ties:map(select(.margin==0))|length,
     flare_ties:map(select(.reference_margin==0))|length,
     flare_gap_multiple_of_eighth:map(select((.reference_margin*8|round)==.reference_margin*8))|length,
     muxrt_gap_multiple_of_eighth:map(select((.margin*8|round)==.margin*8))|length,
     muxrt_margin_median:(map(.margin)|sort|if length==0 then null
         else (.[(length/2|floor)]+.[((length-1)/2|floor)])/2 end)};
[range(384) as $i | $mux[$i] as $m | $panel[0].rows[$i] as $row |
 ($m.top|verified) as $a |
 ($flare[$i].response.choices[0].logprobs.top_logprobs[0] | to_entries |
    map({token_id:(.key|ltrimstr("token_id:")|tonumber),logprob:.value}) |
    sort_by(-.logprob,.token_id)|verified) as $b |
 if $a[0].token_id!=$m.token_ids[0] then error("winner disagrees with emitted ID") else
 ($a|map(.token_id)) as $x | ($b|map(.token_id)) as $y |
 $panel[0].letters[$row.answer] as $answer |
 {same:($x[0]==$y[0]), loss:($y[0]==$answer and $x[0]!=$answer),
  gain:($x[0]==$answer and $y[0]!=$answer),
  overlap:(5-($x-$y|length)),rank:(($x|index($y[0]))//5),reverse:(($y|index($x[0]))//5),
  margin:($a[0].logprob-$a[1].logprob),reference_margin:($b[0].logprob-$b[1].logprob)}
 end] as $rows |
 {summary:$ref[0],ranked_sha256:$ranks,all:($rows|describe),
  losses:($rows|map(select(.loss))|describe),gains:($rows|map(select(.gain))|describe)} |
 if .all.same_winner!=.summary.muxrt_same_as_top1 or .losses.count!=.summary.top1_only_correct or
    .gains.count!=.summary.muxrt_only_correct then error("inconsistent ranking totals") else . end'
