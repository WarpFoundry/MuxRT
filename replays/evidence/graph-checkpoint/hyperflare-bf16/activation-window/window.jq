def med: sort | (.[31]+.[32])/2000000;
if length!=320 or [.[].id]!=[range(4) as $r|range(10) as $i|range(8) as $j|[512,$r,$i,$j]|join("-")] or
   any(.[]; (.ns|type!="number" or isfinite==false or .<=0) or (.score|type!="number" or isfinite==false or .>0) or (.token|type!="number" or .<0 or floor!=.))
then error("invalid series") else . end |
[range(0;320;8) as $i | .[$i:$i+8] |
 if (map([.token,.score])|unique|length)!=1 then error("output mismatch") else . end |
 select((.[0].id|split("-")[2]|tonumber)>=2) |
 .[:4],(.[4:]|reverse)] as $p |
range(4) as $j|$p|{position:$j,pairs:length,ms:(map(.[$j].ns)|med),
 delta_ms:(map(.[$j].ns-.[0].ns)|med),wins:map(select(.[$j].ns<.[0].ns))|length}
