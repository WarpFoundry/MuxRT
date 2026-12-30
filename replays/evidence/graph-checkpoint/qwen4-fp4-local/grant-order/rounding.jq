# Bound the effect of rounding only the final logits. BF16 has 7 fraction
# bits. Restrict this diagnostic to the observed positive exponent bins.
def bf16:
    (if .>=16 and .<32 then 8 elif .>=8 and .<16 then 16
     else error("unsupported logit magnitude") end) as $scale |
    (.*$scale) as $x | ($x|floor) as $i |
    (if $x-$i>0.5 or ($x-$i==0.5 and $i%2==1) then $i+1 else $i end)/$scale;
if ([16.0625,16.1875,15.96875,8.03125]|map(bf16))!=[16,16.25,16,8] then error("rounding check") else . end |
map(select(.step==127)) as $runs |
[["questions",$dev[0],$md[0]],["holdout",$hold[0],$mh[0]]][] as $src |
[$src[2].repeated_misses[] |
    . as $miss |
    ($src[1].rows[]|select(.[0]==$miss.id)) as $record |
    ($runs[]|select(.split==$src[0] and .id==$miss.id)) as $run |
    ($run.logits[0]|bf16) as $best |
    (($run.logits[0]-.gap)|bf16) as $gold |
    if $best<$gold or $record[3]!=$run.token_ids[0] or $record[1]==$record[3] then error("bad comparison") else
      {id,rank,gap,top_id:$record[3],gold_id:$record[1],rounded_top:$best,rounded_gold:$gold,
       could_win:($best==$gold and $record[1]<$record[3])} end
] | if length!=($src[2].repeated_misses|length) then error("missing comparison") else
{split:$src[0],strict:map(select(.rounded_top>.rounded_gold))|length,
 ties:map(select(.rounded_top==.rounded_gold))|length,
 upper_bound:map(select(.could_win))|length,rows:.} end
