#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || exit 2
out=$3
for file in "$out"/run{2,3,4}/peer.identity; do cmp "$out/run1/peer.identity" "$file"; done
jq -es --arg p "$(sha256sum <"$1" | cut -d' ' -f1)" --arg q "$(sha256sum <"$2" | cut -d' ' -f1)" '
def require($ok): if $ok then . else error("invalid order study") end;
def nat: type=="number" and .>=0 and .==floor;
def score: type=="number" and isfinite and .<=0;
def valid: (.local|nat) and (.peer|nat) and (.peer_tie|type=="boolean")
    and (.local_logprob|score) and (.peer_logprob|score);
def changed($keys): [transpose[] | . as $rows |
    select((map([. as $row | $keys[] | $row[.]])|unique|length)>1) | $rows[0].id];
def compare:
    {local_answers:changed(["local"]), local_scores:changed(["local_logprob"]),
     peer_answers:changed(["peer"]), peer_scores:changed(["peer_logprob"])};
def both: [.samples, [.samples[] | {id} + .reverse]];
.[0] as $panel | .[1:] as $runs
| require(length==9 and ($panel.rows|length)==384 and ($panel.rows|map(.id)|unique|length)==384)
| require(all($runs[]; .text_tokenizer_sha256==$panel.tokenizer and .greedy_verified==true and .clamps_before==[0,0,0] and .clamps_after==[0,0,0]))
| require(($runs[:4]|unique|length)==4 and all($runs[:4][];
    .mode=="timing" and .panel_sha256==$p and (.samples|length)==30 and
    all(.samples|to_entries[]; .key as $i | .value |
        .case==$i and .length==[16,128,512][$i%3] and .warmup==($i<6))))
| $runs[4:] | require(map(.mode)==["order","order-warm","order-warm","order"])
| require(all(.[]; .panel_sha256==$q and (.samples|length)==384 and
    all(.samples|to_entries[]; $panel.rows[.key] as $row | .value |
      .id==$row.id and .answer==$panel.letters[$row.answer] and valid and (.reverse|valid))))
| {within_run:map(both|compare), standard:([.[0],.[3]]|map(both[])|compare),
    extra_warmup:([.[1],.[2]]|map(both[])|compare), all:(map(both[])|compare)}
' "$2" "$out"/run{1,2,3,4}/timing.json "$out"/run{1,2,3,4}/scores.json
