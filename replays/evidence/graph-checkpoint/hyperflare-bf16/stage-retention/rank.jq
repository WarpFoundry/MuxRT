def valid($ok): if $ok then . else error("invalid or mismatched rank capture") end;
. as [$current,$observed,$prior,$peer] |
valid(length==4 and ([$current,$prior,$peer]|map([.quality_sha,.tokenizer,[.rows[]|[.id,.answer]]])|unique|length)==1) |
valid($current.quality_sha==$observed.panel_sha256 and $current.tokenizer==$observed.tokenizer and
      [$current.rows[]|[.id,.token,.score]]==[$observed.answers[]|[.id,.token,.logprob]]) |
valid(($current.rows|length)==384 and all([$ranks,$dots][];length==768 and .[:384]==(.[384:]|reverse))) |
[range(384) as $i|$current.rows[$i] as $x|$ranks[$i] as $top|$dots[$i] as $raw|
 valid(($top|length)==16 and ($top|map(.[0])|unique|length)==16 and
       ($top|map(.[0]))==($raw|map(.[0])) and ($top|sort_by(-.[1],.[0]))==$top and
       $top[0][0]==$x.token and all(($top[],$raw[]);length==2 and (.[1]|type=="number" and isfinite))) |
 ($raw|sort_by(-.[1],.[0])) as $sorted |
 {id:$x.id,required:any([$prior,$peer][];.rows[$i].token==$x.answer or .rows[$i].reverse==$x.answer),
  correct:($x.token==$x.answer),raw_correct:($sorted[0][0]==$x.answer),
  tied:($top[0][1]==$top[1][1]),changed:($sorted[0][0]!=$x.token),
  margin:($sorted[0][1]-$sorted[1][1])}] |
{correct:map(select(.correct))|length,reranked:map(select(.raw_correct))|length,
 ties:map(select(.tied))|length,changes:map(select(.changed))|length,
 changed_without_tie:map(select(.changed and (.tied|not))|.id),
 missed:map(select(.required and (.correct|not))|{id,tied,margin,raw_correct}),
 gained:map(select(.raw_correct and (.correct|not))|.id),
 lost:map(select(.correct and (.raw_correct|not))|.id),
 missed_after:map(select(.required and (.raw_correct|not))|.id)}
