def nat: type=="number" and .>=0 and floor==.;
def median: sort | length as $n | (.[($n/2|floor)] + .[(($n-1)/2|floor)])/2;
def summary:
 {requests:length,
  median_prefill_restores:map(.host_restores.prefill)|median,
  median_prefill_mib:map(.host_restores.prefill*.host_restores.slot_bytes/1048576)|median,
  median_first_ms:map(.ms[0])|median,
  median_decode_restores:map(.host_restores.decode)|median,
  median_decode_mib:map(.host_restores.decode*.host_restores.slot_bytes/1048576)|median};
def sequence: map([.token_ids,.logits,.hits,.loads,.expert_bytes]);
if length!=90 or (.[0:45]|sequence)!=($control[:45]|sequence) or
    any(to_entries[]; .key as $i | .value |
        (if ($i>=21 and $i<45) then 1 else 16 end) as $n |
        .loads!=0 or (.ms|length)!=$n or (.token_ids|length)!=$n or
        any(.ms[];type!="number" or (isfinite|not) or .<=0) or
        .host_restores.slot_bytes!=$plan[0].allocation.slot_bytes or
        (.host_restores.prefill|nat|not) or (.host_restores.decode|nat|not) or
        .host_restores.prefill>40*256 or .host_restores.decode>40*8*($n-1)) or
    all(.[];.host_restores.prefill==0) or all(.[];.host_restores.decode==0)
then error("unexpected checkpoint replay or restore counters") else
. as $rows |
{development:(.[21:45]|summary),
 samples:[range(3) as $k |
    {tokens:[16,128,512][$k],
     repeated:([range(6+$k;21;3) as $i | $rows[$i]]|summary),
     rotating:([range(51+$k;90;9) as $i | $rows[$i]]|summary)}]}
end
