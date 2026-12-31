. as $ranks | $labels[0].rows as $rows |
if length!=384 or ($rows|map(first))!=($a[0]|map(first)) or ($rows|map(first))!=($b[0]|map(first))
then error("question order") else . end |
[range(384) as $i | $rows[$i][1] as $y | $ranks[$i] as [$token,$higher,$ties] |
 {correct:($token==$y), rank:($higher+1), tied:($ties>1),
  a:($a[0][$i][1]==$y), b:($b[0][$i][1]==$y)}] |
def summary:
 {count:length, top_ties:map(select(.tied))|length,
  best_possible_correct_rank:(group_by(.rank)|map({key:(.[0].rank|tostring),value:length})|from_entries)};
{development:summary,
 lost_either:map(select((.correct|not) and (.a or .b)))|summary,
 lost_both:map(select((.correct|not) and .a and .b))|summary}
