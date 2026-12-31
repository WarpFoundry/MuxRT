# A single installed service pass. Native scores are logits, so compare
# token IDs only and validate the returned log probabilities separately.
def med: if length==5 then sort[2] else error("round count") end;
if length!=45 or ($native|length)!=45 or ($requests|length)!=45
then error("service coverage") else . end |
to_entries | map(.key as $i | .value | .result as $r |
    if .engine!="probe-muxrt" or .round!=($i/9|floor) or .warmup!=($i%9<6) or
       .sample!=$requests[$i].sample or .prompt!=$requests[$i].prompt or
       $r.ids!=$native[$i].token_ids or
       any([$r.ids,$r.token_logprobs,$r.arrival_ns][];length!=16) or
       any($r.token_logprobs[];type!="number" or .>0 or (isfinite|not)) or
       any([$r.device_prefill_ns,$r.device_decode_ns,$r.arrival_ns[]][];type!="number" or .<=0 or (isfinite|not)) or
       any(range(1;16);. as $j|$r.arrival_ns[$j]<=$r.arrival_ns[$j-1])
    then error("bad service row \($i)") else . end) |
map(select(.warmup==false))|group_by(.prompt|length)|
if map(.[0].prompt|length)!=[16,128,512] then error("length coverage") else
map({tokens:(.[0].prompt|length),
    device_prefill_ms:(map(.result.device_prefill_ns/1e6)|med),
    ttft_ms:(map(.result.arrival_ns[0]/1e6)|med),
    decode_ms:(map(.result.arrival_ns| (.[15]-.[0])/1e6)|med),
    decode_tps:(map(.result.arrival_ns|15e9/(.[15]-.[0]))|med)})
end
