def check($ok): if $ok then . else error("unmatched panel or invalid rankings") end;
check(length==768 and .[:384]==(.[384:]|reverse)) |
.[:384] as $r |
[$current[0],$prior[0],$fresh[0]] as $runs |
check(($runs|map([.timing_sha,.quality_sha,.tokenizer,[.rows[]|[.id,.answer]]])|unique|length)==1) |
check(all($runs[]; (.rows|length)==384 and all(.rows[];.token==.reverse))) |
check($observed[0].panel_sha256==$current[0].quality_sha and $observed[0].tokenizer==$current[0].tokenizer and
      ([$observed[0].answers[]|[.id,.token,.logprob]]==[$current[0].rows[]|[.id,.token,.score]])) |
check($variant[0].panel_sha256==$current[0].quality_sha and $variant[0].tokenizer==$current[0].tokenizer and
  ($variant[0].answers|map(.id))==($current[0].rows|map(.id))) |
[range(384) as $i |
  $r[$i] as $top | $runs[0].rows[$i] as $x | $variant[0].answers[$i] as $v |
  check(($top|length)==16 and ($top|sort_by(-.[1],.[0]))==$top and
     ($top|map(.[0])|unique|length)==16 and $top[0][0]==$x.token) |
  {id:$x.id,reference:any($runs[1:][]; .rows[$i].token==$x.answer),
   correct:($x.answer==$x.token),alternate:($x.answer==$v.token),
   changed:($x.token!=$v.token),tie:($top[0][1]==$top[1][1]),
   gap:([$top[]|select(.[0]==$x.answer)|$top[0][1]-.[1]][0])}] |
{ties:map(select(.tie))|length,correct:map(select(.correct))|length,
 lost:map(select(.reference and (.correct|not))|{id,gap,alternate}),
 alternate_correct:map(select(.alternate))|length,
 alternate_lost:map(select(.reference and (.alternate|not))|.id),
 changes:map(select(.changed))|length,
 regressions:map(select(.correct and (.alternate|not))|.id)}
| . as $report |
  ($ref|check(length==768 and .[:384]==(.[384:]|reverse))|.[:384]) as $dots |
  [range(384) as $i | $dots[$i] as $row | $r[$i] as $top |
    check(($row|map(.[0]))==($top|map(.[0])) and all($row[]; length==2 and (.[1]|type=="number" and isfinite))) |
    $current[0].rows[$i] as $x |
    ($row|sort_by(-.[1],.[0])) as $rank |
    {id:$x.id,changed:($rank[0][0]!=$x.token),tied:($top[0][1]==$top[1][1]),
     ref_correct:($rank[0][0]==$x.answer),max_error:([range(16) as $j|($row[$j][1]-$top[$j][1])|fabs]|max),
     margin:([$rank[]|select(.[0]==$x.answer)|$rank[0][1]-.[1]][0])}] as $audit |
  $report | .lost|=map(. as $item | .+($audit[]|select(.id==$item.id)|{margin,ref_correct})) |
  .changed_by_reference=([$audit[]|select(.changed)]|length) |
  .changed_without_tie=([$audit[]|select(.changed and (.tied|not))]|length) |
  .max_error=($audit|map(.max_error)|max)
| .reference_top_correct=([$audit[]|select(.ref_correct)]|length)
| .reference_top_regressions=[range(384) as $i | $current[0].rows[$i] |
    select(.token==.answer and ($audit[$i].ref_correct|not))|.id]
