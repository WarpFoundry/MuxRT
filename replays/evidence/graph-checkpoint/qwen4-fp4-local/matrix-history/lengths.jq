if length!=2 or any(.[];length!=384) or ($questions|length)!=768 or
    ($labels[0].rows|map(first))!=($questions[:384]|map(.id)) or
    ($questions[:384]|map([.id,.tokens]))!=($questions[384:]|map([.id,.tokens]))
then error("development order") else . end |
. as $picks |
[range(384) as $i | $questions[$i].tokens as $n | $labels[0].rows[$i][1] as $label |
 {bucket:(if $n<128 then "A" elif $n<=512 then "B" else "C" end),
  changed:($picks[0][$i]!=$picks[1][$i]), old:($picks[0][$i]==$label), new:($picks[1][$i]==$label)}] |
group_by(.bucket) | map({bucket:first.bucket,total:length,changed:map(select(.changed))|length,
    prior:map(select(.old))|length,uniform:map(select(.new))|length,
    gained:map(select(.new and (.old|not)))|length,lost:map(select(.old and (.new|not)))|length})
