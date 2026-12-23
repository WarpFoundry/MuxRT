def med: sort | (.[31]+.[32])/2000000;
if length!=480 or [.[].id]!=[(16,128,512) as $n | range(4) as $r | range(10) as $i | range(4) as $j |
    [$n,$r,$i,$j]|join("-")] or any(.[]; (.ns|type!="number" or isfinite==false or .<=0) or (.score|type!="number" or isfinite==false or .>0) or (.token|type!="number" or .<0 or floor!=.))
then error("unexpected timing series") else . end |
[range(0;480;4) as $i | .[$i:$i+4] |
 if (map([.token,.score])|unique|length)!=1 then error("output mismatch") else . end |
 select((.[0].id|split("-")[2]|tonumber)>=2) |
 [.[0],.[1]], [.[3],.[2]]] |
group_by(.[0].id|split("-")[0]|tonumber)[] |
{size:$n,length:(.[0][0].id|split("-")[0]|tonumber),pairs:length,
 base_ms:(map(.[0].ns)|med),extra_ms:(map(.[1].ns)|med),
 delta_ms:(map(.[1].ns-.[0].ns)|med),wins:map(select(.[1].ns<.[0].ns))|length}
