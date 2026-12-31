. as $pred | $labels[0].rows as $rows |
($rows|map(first)) as $ids |
if ($ids|unique|length)!=384 or ($pred|length)!=384 or
    $ids!=($a[0]|map(first)) or $ids!=($b[0]|map(first))
then error("development question order or coverage") else . end |
[range(384) as $i | $rows[$i][1] as $answer |
    {mux:($pred[$i]==$answer), a:($a[0][$i][1]==$answer), b:($b[0][$i][1]==$answer)}] |
{
    questions:length,
    mux_correct:map(select(.mux))|length,
    flare_correct:[(map(select(.a))|length),(map(select(.b))|length)],
    flare_union:map(select(.a or .b))|length,
    mux_only:map(select(.mux and ((.a or .b)|not)))|length,
    lost_first:map(select(.a and (.mux|not)))|length,
    lost_second:map(select(.b and (.mux|not)))|length,
    lost_both:map(select(.a and .b and (.mux|not)))|length,
    lost_union:map(select((.a or .b) and (.mux|not)))|length
}
