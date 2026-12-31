def token: type=="string" and test("^token_id:(0|[1-9][0-9]{0,5})$") and (split(":")[1]|tonumber)<248320;
def score: type=="number" and isfinite and .<=0;
def winners: .top|map(.) as $scores|to_entries|map(select(.value==($scores|max))|.key)|sort;
def check($ok;$msg): if $ok then . else error($msg) end;
def routed: ["decode1","prefill128-no-mtp","prefill256-no-mtp","prefill512-no-mtp","terminal_prefill512-no-mtp"];
def capacity:
  if .=="prefill128-no-mtp" then 128
  elif .=="prefill256-no-mtp" then 256
  elif .=="terminal_prefill512-no-mtp" then 512
  else error("unexpected launch") end;
def ordered($base;$size;$pass;$from):
  . as $i | check(.pass==$pass and [.id,.tokens]==$size and .id==$base[0];"question order") |
  check(.start==$from and (.end|type=="number" and .==floor) and .end>=.start+2 and
        .end<=($events|length);"event boundaries") |
  check((.pick|type=="number" and .==floor and .>=0 and .<248320) and
        (.top|type=="object" and length==5 and
          (to_entries|all(.[];(.key|token) and (.value|score)))) and
        (winners|index("token_id:"+($i.pick|tostring)))!=null;"top five") |
  $events[.start:.end] as $calls |
  check($calls[0]=={event:"launch",match:""} and
        all($calls[1:][];.event=="launch" and (.match|type=="string"));"unexpected graph launch") |
  ($calls[1:]|map(.match|capacity)) as $path |
  check(($path|add)>=.tokens;"insufficient graph capacity") |
  {pass,id,tokens,pick,top,path:$path,tied:((winners|length)>1)};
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
$catalog[0] as $c |
check(.[0:2]==[{"event":"loaded","graphs":19,"symbols":3},{"event":"ready"}];"startup") |
([routed[] as $name | $c[$name] |
  check(.operands.direct_activation_scale_arguments==0 and .operands.gather_to_fused_paths==.a16_fused;"operands") |
  {event:"instantiate",kernels:.kernel_nodes,observed:(3*.a16_fused),match:$name}] +
 [32,16,16,12,1 | {event:"instantiate",kernels:.,observed:0,match:""}]) as $graphs |
check((.[2:12]|sort)==($graphs|sort) and .[12]=={event:"launch",match:""};"construction") |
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
