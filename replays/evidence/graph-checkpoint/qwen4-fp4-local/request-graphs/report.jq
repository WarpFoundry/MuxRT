include "observed";
def stats:
  {questions:length,
   changed_vectors:map(select(.scores_changed))|length,
   changed_ids:map(select(.changed))|length,
   changed_unique:map(select(.changed and (.tied|not)))|length,
   changed_unique_correctness:map(select(.correct1!=.correct2 and (.tied|not)))|length,
   changed_correctness:map(select(.correct1!=.correct2))|length,
   correct_first:map(select(.correct1))|length,
   correct_second:map(select(.correct2))|length,
   muxrt_correct:map(select(.native))|length,
   missed_first:map(select(.correct1 and (.native|not)))|length,
   missed_second:map(select(.correct2 and (.native|not)))|length,
   missed_both_unique:map(select(.correct1 and .correct2 and (.native|not) and (.tied|not)))|length,
   missed_both:map(select(.correct1 and .correct2 and (.native|not)))|length};
def expected:
  if .<=128 then [128] elif .<=256 then [256] elif .<=512 then [512]
  else [512]+(.-512|expected) end;
. as $rows |
$events |
verify_catalog |
$labels[0].rows as $l | $sizes[0][0] as $s |
check(($l|length)==384 and ($s|length)==384 and ($l|map(first)|unique|length)==384 and
      ($native[0][:384]==($l|map([.[0],.[3]])));"development split") |
check(($rows|length)==768 and $rows[-1].end==length;"incomplete run") |
[range(768) as $j |
    ($j%384) as $pos |
    $rows[$j] | ordered($l[$pos];$s[$pos];(1+($j/384|floor));(if $j==0 then 13 else $rows[$j-1].end end))] as $obs |
[range(384) as $j |
    $obs[$j] as $a | $obs[$j+384] as $b | $l[$j] as $r |
    {id:$a.id,tokens:$a.tokens,first:$a.path,second:$b.path,
     same:($a.path==$b.path),changed:($a.pick!=$b.pick),scores_changed:($a.top!=$b.top),
     tied:($a.tied or $b.tied),correct1:($a.pick==$r[1]),correct2:($b.pick==$r[1]),
     native:($r[3]==$r[1])}] |
{all:stats,same_path:map(select(.same))|stats,other_path:map(select(.same|not))|stats,
 by_path:(group_by([.first,.second])|map({first:.[0].first,second:.[0].second}+stats)),
 nonminimum:($obs|map(select(.path!=(.tokens|expected))|{pass,id,tokens,path})),
 tied_requests:($obs|map(select(.tied))|length),
 changed_paths:map(select(.same|not)|.id),
 changed_unique_same_path:map(select(.same and .changed and (.tied|not))|.id),
 missed_either:map(select((.correct1 or .correct2) and (.native|not))|.id),
 missed_both:map(select(.correct1 and .correct2 and (.native|not))|.id),
 missed_both_same_unique:map(select(.same and .correct1 and .correct2 and (.native|not) and (.tied|not))|.id)}
