(.rows|map(select(.id==393))[0].tokens) as $a |
(.rows|map(select(.id==212))[0].tokens) as $b |
if ($a|length)!=175 or ($b|length)!=297 then error("unexpected question length")
elif $mode=="prefix" then
    (1,2,4,8,16,31,32,33,63,64,65,127,128,129,175,255,256,257,297) as $n |
    range(12) as $i | ["prefix",$i,$n,$b[:$n]]
elif $mode=="edge" then
    range(12) as $i | (if $i%2==0 then 128,129 else 129,128 end) as $n |
    ("other","same","flat","suffix") as $kind |
    [$kind,$i,$n,(if $kind=="other" then $a[:$n] elif $kind=="same" then $b[:$n]
        elif $kind=="flat" then [range($n)|198] else $a[-$n:] end)]
elif $mode=="short" then
    range(24) as $i | (203,4781,8381,2464) as $id |
    .rows[] | select(.id==$id) | [($id|tostring),$i,(.tokens|length),.tokens]
else error("unknown mode") end
