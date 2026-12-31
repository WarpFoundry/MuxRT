if length!=90 then error("two speed runs required") else . end |
. as $runs | [range(45) as $i | $runs[$i] as $a | $runs[$i+45] as $b |
 if [$a.prompt,$a.sample,$a.warmup]!=[$b.prompt,$b.sample,$b.warmup] then error("schedule") else
 {tokens:($a.prompt|length),warmup:$a.warmup,changed:($a.result.ids!=$b.result.ids)} end] |
 group_by(.tokens)|map({tokens:.[0].tokens,changed:map(select(.changed))|length,
 measured_changed:map(select(.changed and (.warmup|not)))|length})
