# A balanced crossover with 8 blocks, 4 target lengths and 4 predecessors.
# The suffix in each integer ID encodes the role within a pair.
(.rows|map(select(.id==212))[0].tokens) as $a |
(.rows|map(select(.id==393))[0].tokens) as $b |
if ($a|length)!=297 or ($b|length)!=175 then error("unexpected source") else
range(8) as $block | range(4) as $i | range(4) as $j |
(($i+$block)%4) as $target |
(($j+$block+$target)%4) as $condition |
[128,129,256,297][$target] as $n |
$a[:$n] as $query |
[$query,$b[:16],($b+$b)[:$n],($b+$b+$b)[:512]][$condition] as $prev |
(1000*$block+100*$target+10*$condition) as $key |
{id:$key,tokens:$prev},{id:($key+1),tokens:$query}
end
