def require($ok): if $ok then . else error("inconsistent panel or ranking") end;
def valid: length==16 and (map(.[0])|unique|length)==16 and
    all(.[]; length==2 and (.[0]|type=="number" and .>=0 and floor==.) and
        (.[1]|type=="number" and isfinite));
def counts($key):
    {correct:map(select(.[$key]==.answer))|length,
     changed:map(select(.[$key]!=.native))|length,
     regressions:[.[]|select(.native==.answer and .[$key]!=.answer)|.id],
     recovered:[.[]|select(.lost and .[$key]==.answer)|.id]};
require(($top|length)==768 and ($ref|length)==768 and ($scores[0]|length)==768) |
[0,1] | map(. as $p |
    $inputs[$p] as $in | $baseline[$p] as $run |
    (if $p==0 then $gate[0] else $gate[0].holdout end) as $policy |
    $policy.captures[0].lost_any as $lost |
    require($policy.matching_outputs and ($lost|type=="array") and
        ($policy.captures|all(.correct==([$run.rows[]|select(.token==.answer)]|length)))) |
    require($policy.quality_sha==$run.quality_sha and $sha[$p]==$run.quality_sha and
        ($run.rows|length)==384 and ($in.rows|length)==384 and
        ($policy.captures|length)==2 and all($policy.captures[];.lost_any==$lost)) |
    [range(384) as $i | ($p*384+$i) as $k |
        $top[$k] as $t | $ref[$k] as $r | $in.rows[$i] as $q | $run.rows[$i] as $x |
        require(($t|valid) and ($r|valid) and ($t|map(.[0]))==($r|map(.[0])) and
            $t==($t|sort_by(-.[1],.[0])) and $t[0][0]==$x.token and
            $q.id==$x.id and $in.letters[$q.answer]==$x.answer and
            $scores[0][$k]==[$x.id,$x.token,$x.score] and
            $x.token==$x.reverse and $x.score==$x.reverse_score) |
        ($r|sort_by(-.[1],.[0])) as $sorted |
        ($t|map(select(.[1]==$t[0][1]))|length) as $width |
        require($width<16) |
        ($r[:$width]|sort_by(-.[1],.[0])) as $ties |
        {id:$x.id,length:($q.tokens|length),answer:$x.answer,native:$x.token,
         tied:($width>1),tie_pick:$ties[0][0],precise:$sorted[0][0],
         lost:(($lost|index($x.id))!=null),
         bf16_gap:([$t[]|select(.[0]==$x.answer)|$t[0][1]-.[1]][0]),
         fp64_gap:([$sorted[]|select(.[0]==$x.answer)|$sorted[0][1]-.[1]][0])}
    ] | require(([.[]|select(.lost)|.id]|sort)==($lost|sort) and
        all(.[]; (.lost|not) or (.native!=.answer and .bf16_gap!=null))) |
    {panel:["development","holdout"][$p],native:counts("native").correct,
     ties:map(select(.tied))|length,tie_only:counts("tie_pick"),
     distinct_picks:map(select(.tie_pick!=.precise))|length,
     rerank:counts("precise"),misses:map(select(.lost)|del(.lost))}
)
