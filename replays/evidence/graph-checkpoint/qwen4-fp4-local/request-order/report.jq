include "observed";
def planned:
  [range(8) as $block | range(4) as $i | range(4) as $j |
   (($i+$block)%4) as $t | (($j+$block+$t)%4) as $c |
   [128,129,256,297][$t] as $n |
   ($block*1000+$t*100+$c*10) as $key |
   {id:$key,n:[$n,16,$n,512][$c],key:[$n,16,(-$n),512][$c]},
   {id:($key+1),n:$n,key:$n}];
def stats:
  {requests:length,paths:map(.path)|unique,top_five:map(.top)|unique|length,
   flare_ids:map(.pick)|unique,tied:map(select(.tied))|length,
   muxrt_ids:map(.native)|unique};
. as $rows | $events | verify_catalog |
check(($rows|length)==256 and ($native|length)==256 and $rows[-1].end==length;"run size") |
planned as $s | ($s|map(.key)) as $keys |
[range(256) as $i |
 $s[$i] as $p | $native[$i] as $m |
 check($m.index==$i and $m.first==($keys|index($p.key)) and $m.tokens==$p.n and
       $m.changed_scores==0 and $m.pick==$native[$m.first].pick and
       ($m.pick|type=="number" and floor==. and .>=0 and .<248320);"native repeat") |
 $rows[$i] | ordered([$p.id];[$p.id,$p.n];1;(if $i==0 then 13 else $rows[$i-1].end end)) |
 .+{native:$m.pick,condition:(.id%100/10|floor)}] as $run |
[range(1;256;2) as $i | $run[$i] + {before:$run[$i-1]}] as $targets |
{requests:($run|length),distinct_inputs:($keys|unique|length),
 native_repeat_rows:($native|map(select(.index!=.first))|length),
 native_changed_scores:($native|map(.changed_scores)|add),
 by_target:($targets|group_by(.tokens)|map({tokens:.[0].tokens}+stats)),
 by_condition:($targets|group_by([.tokens,.condition])|map(
     {tokens:.[0].tokens,predecessor:(["same","short","equal_length","long"][.[0].condition]),
      previous_paths:map(.before.path)|unique}+stats)),
 immediate:($targets|map(select(.condition==0))|group_by(.tokens)|map(
   {tokens:.[0].tokens,pairs:length,
    changed_path:map(select(.before.path!=.path))|length,
    changed_scores:map(select(.before.top!=.top))|length,
    changed_ids:map(select(.before.pick!=.pick))|length,
    changed_unique:map(select(.before.pick!=.pick and ((.tied or .before.tied)|not)))|length}))}
