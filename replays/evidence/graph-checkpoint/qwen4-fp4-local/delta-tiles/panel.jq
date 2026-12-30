def grade: {
  count: length,
  correct: map(select(.pick==.answer))|length,
  control_correct: map(select(.base==.answer))|length,
  changed: map(select(.pick!=.base))|length,
  matched_first:map(select(.pick==.first))|length,matched_second:map(select(.pick==.second))|length,
  control_first:map(select(.base==.first))|length,control_second:map(select(.base==.second))|length,
  gained: map(select(.pick==.answer and .base!=.answer)|.id),
  lost: map(select(.pick!=.answer and .base==.answer)|.id),
  missed_both: map(select(.both and .pick!=.answer)|.id),
  control_missed_both: map(select(.both and .base!=.answer)|.id)
};
$labels[0].rows as $r |
if ($r|length)!=384 or ($r|map(first)|unique|length)!=384 or
   any([$first[0],$second[0],$lengths[0][0],$test[0]][];map(first)!=($r|map(first))) or
   any($test[0][];length!=2 or (.[1]|type!="number" or floor!=. or .<0 or .>=248320))
then error("development panel mismatch") else
[range(384) as $i |
 $r[$i] as [$id,$answer,$unused,$base] |
 {id:$id,answer:$answer,base:$base,pick:$test[0][$i][1],tokens:$lengths[0][0][$i][1],
  first:$first[0][$i][1],second:$second[0][$i][1],
  both:($first[0][$i][1]==$answer and $second[0][$i][1]==$answer)}] |
{all:grade,short:map(select(.tokens<=128))|grade,
 long:map(select(.tokens>128))|grade}
end
