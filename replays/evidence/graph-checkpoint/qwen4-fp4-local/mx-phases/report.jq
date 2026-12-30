# Reference records are in capture order, then request order. Each
# continuation is replayed under all three policies before advancing.
def mean: add/length;
def median: sort | length as $n | (.[($n-1)/2|floor]+.[$n/2|floor])/2;
def stats:
    {positions:length, same_winner:map(select(.match))|length,
     mean_abs_logp:map(.err)|mean,median_abs_logp:map(.err)|median,
     mean_ref_nll:map(.nll)|mean};
def by_phase:
    {first:map(select(.step==0))|stats,decode:map(select(.step>0))|stats};
if length!=201 or ($refs|length)!=60 or ($control|length)!=45 or
    (.[0:21]|map(.token_ids))!=($control|unique_by(.sample)|map(.result.ids)) or
    any(.[];(.token_ids|length)!=16 or any(.token_ids[];floor!=. or .<0 or .>=248320))
then error("incomplete replay or control mismatch") else .[21:] end |
. as $rows |
[range(60) as $j |
    $refs[$j] as $ref |
    ([$control[]|select(.sample==$ref.sample)][0]) as $original |
    if $original.prompt!=$ref.prompt or $ref.warmup!=false or $ref.engine!="local-flare" or
       ($ref.result.ids|length)!=16 or ($ref.result.token_logprobs|length)!=16 or
       $rows[$j*3].token_ids[0]!=$original.result.ids[0] or
       $rows[$j*3].token_ids[0]!=$rows[$j*3+1].token_ids[0] or
       $rows[$j*3].ref_logp[0]!=$rows[$j*3+1].ref_logp[0]
       or $rows[$j*3+1].token_ids[1:]!=$rows[$j*3+2].token_ids[1:] or
       $rows[$j*3+1].ref_logp[1:]!=$rows[$j*3+2].ref_logp[1:]
    then error("reference input or first-token mismatch") else . end |
    range(3) as $p | $rows[$j*3+$p] as $row |
    if ($row.ref_logp|length)!=16 or any($row.ref_logp[];type!="number" or isfinite==false or .>0)
    then error("invalid scores") else . end |
    range(16) as $i |
    {policy:$p,tokens:($ref.prompt|length),step:$i,source:($j/15|floor),
     match:($row.token_ids[$i]==$ref.result.ids[$i]),nll:(-$row.ref_logp[$i]),
     err:(($row.ref_logp[$i]-$ref.result.token_logprobs[$i])|fabs)}
] | group_by(.policy) | map({policy:.[0].policy,all:by_phase,
    lengths:group_by(.tokens)|map({tokens:.[0].tokens}+by_phase),
    captures:group_by(.source)|map({source:.[0].source}+by_phase)})
