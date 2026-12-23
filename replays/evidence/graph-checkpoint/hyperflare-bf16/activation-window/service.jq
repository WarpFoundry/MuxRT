def median: sort | (.[55]+.[56])/2000000;
if length!=560 or any(.[]; (.ids|length)!=1 or (.token_logprobs|length)!=1 or
    (.arrival_ns|length)!=1 or .arrival_ns[0]<=0)
then error("invalid service measurements") else . end |
[range(70) as $i | .[8*$i:8*$i+8] |
 if (map([.ids,.token_logprobs])|unique|length)!=1 then error("different predictions") else . end |
 select($i%10>=2) | map(.arrival_ns[0]) | .[:4],(.[4:]|reverse)] as $p |
range(4) as $j | $p | {position:$j,pairs:length,ms:(map(.[$j])|median),
 delta_ms:(map(.[$j]-.[0])|median),wins:map(select(.[$j]<.[0]))|length}
