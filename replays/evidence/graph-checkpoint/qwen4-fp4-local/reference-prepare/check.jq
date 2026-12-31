if map(.arm)!=["control1","parallel1","parallel2","control2"] or
   (map(.plan)|unique|length)!=1 or
   any(.[]; .before!="local" or .after!="installed" or (.ns|type!="number" or .<=0 or (isfinite|not))) then
    error("unexpected preparation sequence")
else
    [.[0].ns,.[3].ns] as $a | [.[1].ns,.[2].ns] as $b |
    {serial_seconds:($a|map(./1e9)),parallel_seconds:($b|map(./1e9)),
     elapsed_ratio:(($b|add)/($a|add))}
end
