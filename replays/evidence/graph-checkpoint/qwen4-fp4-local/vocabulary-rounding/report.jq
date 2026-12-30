# All paths use the same frozen order. A maximum tie uses the lowest ID.
def valid: type=="number" and floor==. and .>=0 and .<248320;
def finite: type=="number" and isfinite;
def check($r):
  length==384 and map(.id)==($r|map(first)) and
  all(.[];(.fp32|valid) and (.best|finite) and (.expected|finite) and
      (.exact_ties>=1 and .exact_ties<=(.max_ids|length)) and
      (.gap|finite and .>=0) and (.rounded_gap|finite and .>=0) and
      (.max_ids|type=="array" and length>0 and all(.[];valid) and unique==.) and
      (. as $x | (.max_ids|index($x.fp32))!=null));
def summarize($r;$first;$second;$rounded):
  [to_entries[] | .key as $i | .value as $x |
    $r[$i] as [$id,$label,$a4,$base] |
    (if $rounded then $x.max_ids[0] else $x.fp32 end) as $pick |
    (if $rounded then $x.rounded_gap else $x.gap end) as $gap |
    if ($x.max_ids|index($label)!=null)!=($x.rounded_gap==0) then error("bad tie set") else
    {id:$id,good:($pick==$label),original:($base==$label),changed:($pick!=$base),
     both:($first[$i][1]==$label and $second[$i][1]==$label),gap:$gap,
     tied:(if $rounded then ($x.max_ids|length)>1 else $x.exact_ties>1 end)} end ] |
  {correct:map(select(.good))|length,changed:map(select(.changed))|length,
   lost:map(select(.original and (.good|not))|.id),gained:map(select(.good and (.original|not))|.id),
   ties:map(select(.tied))|length,
   impossible_by_tie_break:map(select(.both and .gap>0)|.id),
   missed_both:map(select(.both and (.good|not))|.id),
   short:map(select(.id==203 or .id==4781 or .id==8381 or .id==2464)|{id,good,gap,tied})};
$labels[0].rows as $r |
if ($r|length)!=384 or ($r|map(first)|unique|length)!=384 or
   any([$f1[0],$f2[0]][];map(first)!=($r|map(first))) or
   any([$a8[0],$a16[0],$terminal[0]][];check($r)|not) or ($a8[0]|map(.fp32))!=($r|map(.[3]))
then error("bad development capture") else
  [("a8","a16","terminal") as $mode | (false,true) as $round |
    {activation:$mode,output:(if $round then "bf16" else "fp32" end)} +
    ((if $mode=="a8" then $a8[0] elif $mode=="a16" then $a16[0] else $terminal[0] end)|summarize($r;$f1[0];$f2[0];$round))]
end
