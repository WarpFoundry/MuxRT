def median: sort | length as $n | (.[($n/2|floor)]+.[(($n-1)/2|floor)])/2;
def score: {
    requests:length,
    prefill:map(.host_restores.prefill)|add,
    decode:map(.host_restores.decode)|add,
    first_ms:map(.ms[0])|median,
    decode_tps:(if (.[0].ms|length)==1 then null else map(15000/(.ms[1:]|add))|median end)
};
def metrics:
    . as $a |
    {development:(.[21:45]|score),
     repeated:[range(3) as $k|[$a[range(6+$k;21;3)]]|score],
     changing:[range(3) as $k|[$a[range(51+$k;90;9)]]|score],
     all_prefill:map(.host_restores.prefill)|add,all_decode:map(.host_restores.decode)|add};
def natural: type=="number" and floor==. and .>=0;
def identity: map([.token_ids,.logits,.expert_bytes,.loads]);
def dispatch: map(.hits+.host_restores.prefill+.host_restores.decode);
if length!=90 or ($base|length)!=90 or identity!=($base|identity) or dispatch!=($base|dispatch)
    or any([.,$base][][];
       .host_restores.slot_bytes!=1769472 or .loads!=0 or
       (.hits|natural|not) or (.host_restores.prefill|natural|not) or
       (.host_restores.decode|natural|not) or (.ms|length)!=(.token_ids|length) or
       any(.ms[];type!="number" or (isfinite|not) or .<=0))
then error("invalid cache comparison")
else {control:($base|metrics),retained:metrics} end
