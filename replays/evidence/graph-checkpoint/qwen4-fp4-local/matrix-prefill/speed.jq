def med:sort|if length!=5 then error("rounds") else .[2] end;
def stats:
 {first_ms:(map(.ms[0])|med),decode_tps:(map(15000/(.ms[1:]|add))|med),
  prefill_restores:(map(.host_restores.prefill)|med)};
if length!=90 or ($prompts|length)!=45 or
   any($prompts|to_entries[]; .key as $i | .value | (.prompt|length)!=[16,128,512][$i%3] or .warmup!=($i%9<6) or .round!=($i/9|floor)) or
   any(.[]; .error!=null or (.token_ids|length)!=16 or (.ms|length)!=16 or
       (.logits|length)!=16 or any(.ms[]; .<=0 or (isfinite|not)) or
       any(.logits[]; isfinite|not) or .host_restores.slot_bytes!=1769472)
then error("bad speed run") else . end |
. as $runs |
[range(45) as $i | $prompts[$i] as $p |
 if $p.warmup==false then
 {tokens:($p.prompt|length),round:$p.round,a:$runs[$i],b:$runs[$i+45]}
 else empty end] |
group_by(.tokens) |
if map(.[0].tokens)!=[16,128,512] then error("lengths") else . end |
map(if map(.round)!=[0,1,2,3,4] then error("schedule") else . end |
 {tokens:.[0].tokens,control:(map(.a)|stats),trial:(map(.b)|stats),
  faster:map(select(.b.ms[0]<.a.ms[0]))|length,
  same_first_id:map(select(.a.token_ids[0]==.b.token_ids[0]))|length,
  same_tokens:map(select(.a.token_ids==.b.token_ids))|length,
  same_scores:map(select(.a.logits==.b.logits))|length})
