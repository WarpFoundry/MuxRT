def valid:
    (.ok.token_ids | type=="array" and length==$count and all(.[];type=="number" and .>=0 and floor==.)) and
    (.ok.token_logprobs | type=="array" and length==$count and all(.[];type=="number" and isfinite and .<=0));
$panel[0].rows as $rows |
if ($count!=1 and $count!=3) or ($rows|length)!=384 or ($rows|map(.id)|unique|length)!=384 or
   length!=1152 or any(.[];valid|not)
then error("incomplete panel replay") else . end |
[range(384) as $i | $rows[$i] as $row | ($row.tokens|length) as $n |
 .[3*$i].ok as $ref |
 range(3) as $j | [512,256,127][$j] as $cap | .[3*$i+$j] |
 [.trace[] | select(.phase=="prefill") | .resources.cached_tokens] as $ends |
 ([0]+$ends) as $points |
 if (.trace|map(.phase))!=([ $ends[] | "prefill" ]+[range(1;$count)|"decode"]) or
    [.trace[] | select(.phase=="decode") | .resources.cached_tokens]!=[range(1;$count)|$n+.]
 then error("unexpected decode progress for \($row.id) at \($cap)") else . end |
 if $n<1 or $ends[-1]!=$n or any($ends[];type!="number" or floor!=.) or
    any(range(1;($points|length)); . as $k | ($points[$k]-$points[$k-1]) | .<=0 or .>$cap)
 then error("unexpected prefill progress for \($row.id) at \($cap) ends=\($ends)") else
 {id:$row.id,cap:$cap,steps:($ends|length),changed:(.ok!=$ref)} end] |
{requests:length,limits:(group_by(.cap)|map({cap:.[0].cap,split:map(select(.steps>1))|length})),
 changed:map(select(.changed)|{id,cap})}
