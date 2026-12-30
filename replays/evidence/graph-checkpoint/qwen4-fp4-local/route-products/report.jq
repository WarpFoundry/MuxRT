def integer($min;$max): type=="number" and floor==. and .>=$min and .<=$max;
def nonnegative: type=="number" and isfinite and .>=0;
def valid($expected):
  (.winner|integer(0;248319)) and (.rank|integer(1;248320)) and
  (.ties|integer(1;248320)) and (.gap|nonnegative) and
  ((.rank==1)==(.winner==$expected)) and (.rank!=1 or .gap==0) and
  (.changed|integer(0;248320)) and (.max_delta|nonnegative) and
  ((.changed==0)==(.max_delta==0));
$labels[0].rows as $r | $r|map(first) as $ids |
if ($ids|unique|length)!=384 or ($ids|length)!=384 or
   any([$f1[0],$f2[0],$lengths[0][0]][];map(first)!=$ids) or
   ($capture[0]|map(.id))!=$ids
then error("development ID mismatch") else
[range(4) as $mode |
 [range(384) as $i |
  $r[$i] as [$id,$expected,$unused,$base] |
  $capture[0][$i].modes as $m | $m[$mode] as $x |
  if ($m|length)!=4 or ($x|valid($expected)|not) or $m[0].winner!=$base or $m[0].changed!=0
  then error("invalid row \($id)") else
  {id:$id,correct:($expected==$x.winner),original:($expected==$base),
   both:($expected==$f1[0][$i][1] and $expected==$f2[0][$i][1]),
   tokens:$lengths[0][0][$i][1],different:($x.winner!=$base)} + $x end] |
 {mode:["control","routed","shared","both"][$mode],
  correct:map(select(.correct))|length, changed_answers:map(select(.different))|length,
  lost:map(select(.original and (.correct|not))|.id),
  gained:map(select(.correct and (.original|not))|.id),
  missed_both:map(select(.both and (.correct|not))|.id),
  short_control_misses:map(select(.both and (.original|not) and .tokens<=128)|{id,rank,gap}),
  changed_scores:map(.changed)|add,max_delta:map(.max_delta)|max}]
end
