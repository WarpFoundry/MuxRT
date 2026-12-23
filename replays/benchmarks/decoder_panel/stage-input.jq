def valid_turn:
    (.arrival_ns | type=="array" and length==16 and .==sort and all(.[];type=="number" and .>0))
    and (.ids|length)==16 and (.token_logprobs|length)==16;

if $round=="" then
    if .panel_sha256!=$sha or .mode!="timing" or .greedy_verified!=true then
        error("expected a verified paired timing run")
    else {samples} end
else
    if ($round!="first" and $round!="repeat") or .timing_sha!=$sha or
       .tokenizer!=$panel[0].local_source_sha256["tokenizer.json"] or
       (.tokenizer|type)!="string" or .before!=[0,0,0] or .after!=.before or
       (.first|length)!=30 or (.repeat|length)!=30 or
       [.first[].ids]!=[.repeat[].ids] then error("invalid separate service run")
    else
        {samples:(.[$round]|to_entries|map(.key as $i|
          {case:$i,length:($panel[0].samples[$i].prompt|length),
           warmup:$panel[0].samples[$i].warmup,local:.value}))}
    end
end |
if (.samples|length)==30 and all(.samples|to_entries[];
    .value.case==.key and .value.length==[16,128,512][.key%3] and
    .value.warmup==(.key<6) and (.value.local|valid_turn))
then . else error("invalid timing panel") end
