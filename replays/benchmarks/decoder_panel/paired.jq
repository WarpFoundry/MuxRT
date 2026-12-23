# jq -s -f paired.jq prompts.json labels.json first.json repeat.json quality.json
# Bind report hashes to the supplied panels via paired.sh.
def require($ok; $why): if $ok then . else error($why) end;
def nat: type=="number" and .>=0 and .==floor;
def score: type=="number" and isfinite and .<=0;
def timed:
    (.token_logprobs|type=="array" and length==16 and all(.[];score)) and
    (.ids|type=="array" and length==16 and all(.[];nat)) and
    (.arrival_ns|type=="array" and length==16 and .[0]>0 and all(.[];nat) and .==sort);
def median: sort | require(length==8;"wrong bucket size") | (.[3]+.[4])/2000000;
def times($side):
    map(.[$side].arrival_ns) | {first_ms:(map(.[0])|median),decode15_ms:(map(.[15]-.[0])|median)};
def summarize:
    .samples[6:]|group_by(.length)|map({tokens:.[0].length,local:times("local"),peer:times("peer")}
        | .first_ok=(.local.first_ms<=.peer.first_ms)
        | .decode_ok=(.local.decode15_ms<=.peer.decode15_ms));
. as [$prompts,$labels,$a,$b,$q]
| require(all([$a,$b,$q][];.greedy_verified==true and (.clamps_before|type=="array" and length==3 and all(.[];nat)) and .clamps_before==.clamps_after); "missing verified greedy sampling")
| require(length==5 and ($prompts.samples|length)==30 and ($labels.rows|length)==384
    and ($labels.rows|map(.id)|unique|length)==384
    and $labels.tokenizer==$prompts.local_source_sha256["tokenizer.json"]
    and ($labels.tokenizer|test("^[a-f0-9]{64}$")); "panel mismatch")
| require(all([$a,$b,$q][]; .text_tokenizer_sha256==$labels.tokenizer); "missing or mismatched verified decoder")
| require($a.peer==$b.peer and $b.peer==$q.peer and ($a.peer|test("^[1-9][0-9]{0,4}$"))
    and ($a.peer|tonumber)<=65535; "expected one independent loopback peer")
| require(all([$a,$b][];
    .mode=="timing" and .panel_sha256==$prompt_sha and (.samples|length)==30
    and all(.samples|to_entries[]; .key as $i | .value |
        .case==$i and .length==[16,128,512][$i%3] and .warmup==($i<6)
        and .local_first==($i%2==0) and .length==($prompts.samples[$i].prompt|length)
        and .warmup==$prompts.samples[$i].warmup and (.local|timed) and (.peer|timed)));
    "invalid timing data or order")
| require([$a.samples[]|[.local.ids,.peer.ids]]==[$b.samples[]|[.local.ids,.peer.ids]];
    "unstable generation")
| require($q.mode=="quality" and $q.panel_sha256==$quality_sha and ($q.samples|length)==384
    and all($q.samples|to_entries[]; $labels.rows[.key] as $row | .value |
       .id==$row.id and .answer==$labels.letters[$row.answer] and (.answer|nat)
       and (.local_logprob|score) and (.peer_logprob|score) and (.local|nat) and (.peer|nat)); "answer or identity mismatch")
| ($reverse or any($q.samples[];has("reverse"))) as $both
| require(($both|not) or all($q.samples[];
      .reverse.local==.local and .reverse.peer==.peer and
      (.reverse.local_logprob|score) and (.reverse.peer_logprob|score));
    "missing reverse scores or unstable answers")
| (if $both then
    def drift($side):
        ($side+"_logprob") as $field |
        {questions:[$q.samples[] | select(.[$field]!=.reverse[$field]) | .id],
         timing_cases:[$a.samples[] | .case as $i |
             select(.[$side].token_logprobs!=$b.samples[$i][$side].token_logprobs) | $i]};
    {score_drift:{local:drift("local"),peer:drift("peer")}}
   else {} end) as $repeat
| [$a,$b]|map(summarize) as $runs
| ($q.samples | {local:map(select(.local==.answer))|length,
                  peer:map(select(.peer==.answer))|length,
                  lost:map(select(.peer==.answer and .local!=.answer)|.id),
                  gained:map(select(.local==.answer and .peer!=.answer)|.id)}) as $quality
| {runs:$runs,quality:$quality,
   timing_ok:all($runs[][];.first_ok and .decode_ok),quality_ok:($quality.lost==[])}
| . + $repeat
| if $both then .quality_ok = (.quality_ok and all(.score_drift[][];length==0)) else . end
