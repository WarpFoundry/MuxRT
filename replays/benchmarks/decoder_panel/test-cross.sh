#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
run() {
    jq -en --arg hash fixture --argjson tweak "$1" '
      ("f"*64) as $tokenizer |
      {letters:{A:1,B:2},tokenizer:$tokenizer,rows:[{id:4,answer:"A"},{id:9,answer:"B"}]},
      ({mode:"cross",peer:"18789",text_tokenizer_sha256:$tokenizer,panel_sha256:$hash,
       greedy_verified:true,clamps_before:[0,0,0],clamps_after:[0,0,0],
       samples:[ [4,0,false,true],[4,1,false,false],[9,1,false,true],[9,0,false,false],
                 [9,0,true,true],[9,1,true,false],[4,1,true,true],[4,0,true,false]] |
          map({id:.[0],arm:.[1],reverse:.[2],local_first:.[3],local:2,peer:1,
               answer:(if .[0]==4 then 1 else 2 end),local_logprob:-1,peer_logprob:-2,peer_tie:false})}
       | .samples[1] += $tweak)
    ' | jq -es --arg hash fixture -f cross.jq
}
run '{}' | jq -e '.lost==[4] and ([.local[],.peer[],.local_score[],.peer_score[]]|all(.==[]))'
run '{"peer_logprob":-1,"local":1}' | jq -e '
    .lost==[] and .peer_score.forward==[4] and .peer_score.reverse==[] and
    .peer_score.second_arm==[4] and .local.first_arm==[] and .local.forward==[4]'
for bad in '{"arm":0}' '{"reverse":true}' '{"id":9}' '{"answer":2}' '{"peer_logprob":1}' '{"local_first":true}';do
    if run "$bad" >/dev/null 2>&1;then echo "accepted invalid row $bad" >&2;exit 1;fi
done
