def positive: type=="number" and isfinite and .>0;
def median: sort | if length==5 then .[2] else error("expected five samples") end;
if length!=405
then error("run length") else . end |
to_entries | map(
    (if .key<21 then 16 else 1 end) as $n | .value |
    if .error!=null or (.ms|length)!=$n or (.logits|length)!=$n or (.token_ids|length)!=$n or
       any(.ms[];positive|not) or any(.logits[];type!="number" or (isfinite|not)) or
       any(.token_ids[];type!="number" or .<0 or .>=248320 or floor!=.)
    then error("invalid request result") else . end
) as $rows |
[range(3) as $k |
 [range(6+$k;21;3) as $i | $rows[$i] |
  {first_ms:.ms[0],decode_tps:(15000/(.ms[1:]|add))}] as $samples |
 {tokens:[16,128,512][$k],first_ms:($samples|map(.first_ms)|median),
  decode_tps:($samples|map(.decode_tps)|median)}]
