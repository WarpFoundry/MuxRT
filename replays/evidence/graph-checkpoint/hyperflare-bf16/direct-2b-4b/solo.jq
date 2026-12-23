def median: sort|if length==8 then (.[3]+.[4])/2000000 else error("expected eight trials") end;
def timing($idx):
 [range(6+$idx;30;3) as $i|.[$i].arrival_ns] |
 {first_ms:(map(.[0])|median),decode15_ms:(map(.[15]-.[0])|median)};
def stats:
 if (.before!=.after or (.rows|length)!=384 or (.first|length)!=30 or (.repeat|length)!=30 or
    any((.first[],.repeat[]); (.ids|length)!=16 or (.arrival_ns|length)!=16 or (.arrival_ns|sort)!=.arrival_ns))
 then error("invalid panel") else . end |
 {forward:([.rows[]|select(.answer==.token)]|length),
 reverse:([.rows[]|select(.answer==.reverse)]|length),
 drift:[.rows[]|select(.token!=.reverse)|.id],
 timing_changes:[range(30) as $i|select(.first[$i].ids!=.repeat[$i].ids)|$i],
 timings:[(.first,.repeat)|[range(3) as $i|{tokens:[16,128,512][$i]}+timing($i)]]};
if length!=2 or (map([.tokenizer,.timing_sha,.quality_sha,[.rows[]|[.id,.answer]]])|unique|length)!=1 then error("unmatched inputs") else . end |
. as [$a,$b] |
{local:($a|stats),peer:($b|stats),
lost:[range(384) as $i|$a.rows[$i] as $x|$b.rows[$i] as $y|
 select(($y.token==$y.answer or $y.reverse==$y.answer) and ($x.token!=$x.answer or $x.reverse!=$x.answer))|$x.id],
gained:[range(384) as $i|$a.rows[$i] as $x|$b.rows[$i] as $y|
 select($x.token==$x.answer and $x.reverse==$x.answer and $y.token!=$y.answer and $y.reverse!=$y.answer)|$x.id]} |
.matches=[range(2) as $j|range(3) as $k|.local.timings[$j][$k] as $l|.peer.timings[$j][$k] as $p|
 {round:($j+1),tokens:$l.tokens,first_ok:($l.first_ms<=$p.first_ms),decode_ok:($l.decode15_ms<=$p.decode15_ms)}]
