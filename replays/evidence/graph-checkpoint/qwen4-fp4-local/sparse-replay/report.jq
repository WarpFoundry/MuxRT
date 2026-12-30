# One row per prompt. The final layer only projects the readout row.
def covered: if .<128 then 0 elif .<=512 then . elif .<640 then 512 else . end;
def ok_count: type=="number" and floor==. and .>=0;
def check($n):
  . as $s |
  length==16 and all(.[];ok_count) and
  .[14]==(($n|covered)*39*8*512) and .[15]<=.[14] and
  all(range(0;14;2);. as $i |
      $s[$i]<=$s[14] and $s[$i+1]<=$s[15] and
      $s[$i]+$s[$i+1]>=$s[15] and $s[$i]+$s[$i+1]<=$s[14] and
      ($i==0 or ($s[$i]>=$s[$i-2] and $s[$i+1]<=$s[$i-1])));
$labels[0].rows as $r | $lengths[0][0] as $lens |
if length!=384 or map(.id)!=($r|map(first)) or map(.id)!=($lens|map(first)) or
   map(.pick)!=($r|map(.[3])) or (map(.id)|unique|length)!=384 or
   any(to_entries[];.key as $i|(.value.stats|check($lens[$i][1]))|not)
then error("incomplete or invalid shadow comparison") else
map(.stats) as $s |
{prompts:length,compared:map(select(.stats[14]>0))|length,
 elements:map(.stats[14])|add,changed:map(.stats[15])|add,
 rules:[range(7) as $b | ($b*2) as $i |
  {factor_ppm:pow(2;$b),recomputed:($s|map(.[$i])|add),
   missed:($s|map(.[$i+1])|add),affected_prompts:($s|map(select(.[$i+1]>0))|length)}]}
end
