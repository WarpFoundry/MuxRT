(.rows|map(select(.id==212))[0].tokens) as $a |
if ($a|length)!=297 then error("unexpected development input") else
range(12) as $i | (if $i%2==0 then 129,256,257,512 else 512,257,256,129 end) as $n |
("flat","cycle") as $kind | [$kind,$i,$n,(if $kind=="flat" then [range($n)|198] else ($a+$a)[:$n] end)]
end
