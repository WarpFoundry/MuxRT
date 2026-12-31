def median: sort|length as $n | (.[($n/2|floor)] + .[(($n-1)/2|floor)])/2;
def identity: map([.token_ids,.logits,.expert_bytes,.loads]);
if length!=405 or identity!=($base|identity) or
   any(.[]; .host_restores.slot_bytes!=1769472 or .loads!=0 or
              any(.ms[];type!="number" or .<=0 or (isfinite|not)))
then error("unexpected panel") else
. as $t |
def pairs($start;$end):
  [range($start;$end) as $i |
     {old:$base[$i].ms[0],new:$t[$i].ms[0],copies:$t[$i].host_restores.prefill,
      saved:($t[$i].hits-$base[$i].hits)}] |
  {count:length,control_ms:map(.old)|median,candidate_ms:map(.new)|median,
   faster:map(select(.new<.old))|length,copies:map(.copies)|add,additional_hits:map(.saved)|add};
{all:pairs(21;405),after_initial_24:pairs(45;405)}
end
