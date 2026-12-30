# Count each unique history once. An incomplete history means the four
# recorded trajectories branched before this position.
if ($refs|length)!=60 or length!=201 then error("incomplete captures") else .[21:] end |
. as $trials |
[range(60) as $j | $refs[$j] as $r |
 if $r.sample!=6+($j%15) or $r.round!=(($j%15)/3|floor) then error("capture order") else . end |
 range(16) as $i |
 {key:[$r.sample,$i,$r.result.ids[:$i]],winner:$r.result.ids[$i],
  predictions:[range(3) as $p|$trials[3*$j+$p].token_ids[$i]],
  logp:[range(3) as $p|$trials[3*$j+$p].ref_logp[$i]]}
] | group_by(.key) |
map(if (map(.predictions)|unique|length)!=1 or
       (group_by(.winner)|any((map(.logp)|unique|length)!=1))
    then error("different predictions for identical history") else . end |
    {first:(.[0].key[1]==0),size:length,winners:map(.winner)|unique,p:.[0].predictions}) |
def counts:
    {histories:length,positions:(map(.size)|add//0),coverage:[range(3) as $p |
     map(.p[$p] as $id | select(.winners|index($id)!=null))|length],
     gains:map(select(.p[0]!=.winners[0] and .p[1]==.winners[0] and (.winners|length)==1))|length,
     losses:map(select(.p[0]==.winners[0] and .p[1]!=.winners[0] and (.winners|length)==1))|length};
group_by(if .size<4 then "branched" elif (.winners|length)>1 then "split" else "unanimous" end) |
map({class:(.[0]|if .size<4 then "branched" elif (.winners|length)>1 then "split" else "unanimous" end),
     first:map(select(.first))|counts,decode:map(select(.first|not))|counts})
