def token: type=="string" and test("^token_id:(0|[1-9][0-9]{0,5})$") and (split(":")[1]|tonumber)<248320;
def score: type=="number" and isfinite and .<=0;
def winners: .top|map(.) as $scores|to_entries|map(select(.value==($scores|max))|.key)|sort;
def valid:
  (.pred|token) and (.score|score) and (.top|type=="object" and length==5 and
    (to_entries|all(.[];(.key|token) and (.value|score)))) and
    .top[.pred]==.score and (.top|map(.)|max)==.score;
def schedule: map([(.kind//"prefix"),.repeat,.n]);
def stats:
  {kind:(.[0].kind//"prefix"),n:.[0].n,requests:length,
   vectors:(map(.top)|unique|length),emitted:(map(.pred)|unique),
   ties:(map(select((winners|length)>1))|length),
   unique_winners:(map(winners|select(length==1)|first)|unique)};
def by_input: group_by(.kind,.n)|map(stats);
def capacity:
  .nodes as $n |
  [128,256,512] | map(. as $c |
    ((if $c==512 then "terminal_" else "" end)+"prefill"+($c|tostring)+"-no-mtp") as $key |
    select($records[0][$key].kernel_nodes==$n)|$c) |
  if length==1 then .[0] else error("unexpected graph count") end;
[ (1,2,4,8,16,31,32,33,63,64,65,127,128,129,175,255,256,257,297) as $n |
    range(12) as $i | ["prefix",$i,$n] ] as $p |
[ range(12) as $i | (if $i%2==0 then 128,129 else 129,128 end) as $n |
    ("other","same","flat","suffix") as $k | [$k,$i,$n] ] as $e |
if ($prefix|schedule)!=$p or ($edge|schedule)!=$e or ($trace|schedule)!=$e or
   ($native|schedule)!=($p+$e) or ($graphs|length)!=96 or
   any(($prefix+$edge+$trace+$native)[]; valid|not) or
   any(($prefix+$edge+$trace)[]; .cache!=0 or .drafts!=0 or (.ms|type!="number" or .<=0)) or
   any(($edge+$trace)[]; .bytes|type!="number" or .<0 or floor!=.)
then error("request schedule, score, transfer or sampling mismatch") else . end |
($trace|to_entries|map(.value+$graphs[.key]|.capacity=capacity)) as $matched |
if any($matched[]; .n>.capacity or
    (if .capacity==128 then [.sorted,.scatter,.tiled]!=[78,0,0]
     else [.sorted,.scatter,.tiled]!=[0,78,31] end))
then error("unexpected dispatch") else . end |
{prefix:($prefix|by_input),edge:($edge|by_input),native:($native|by_input),
 graphs:($matched|group_by(.graph)|map({
    graph:.[0].graph,capacity:.[0].capacity,nodes:.[0].nodes,requests:length,
    inputs:by_input}))}
| .prefix_comparison=($prefix | group_by(.n) | map(
    .[0].n as $n |
    ($native|map(select(.n==$n and .kind=="prefix"))) as $m |
    {n:$n,identical_scores:([range(12) as $i|select(.[$i].top==$m[$i].top)]|length),
     identical_top_five_sets:([range(12) as $i|select((.[$i].top|keys)==($m[$i].top|keys))]|length),
     identical_ids:([range(12) as $i|select(.[$i].pred==$m[$i].pred)]|length)}))
| [range(24) as $i | (["203",$i,82],["4781",$i,107],["8381",$i,128],["2464",$i,100])] as $s
| if ($short|schedule)!=$s or ($sg|length)!=96 or
    any($short[];(valid|not) or .drafts!=0 or .cache!=0 or
        (.ms|type!="number" or .<=0) or (.bytes|type!="number" or .<0 or floor!=.))
  then error("invalid short question replay") else . end
| .short=($short|to_entries|map(.value+$sg[.key]|.capacity=capacity) |
    group_by(.kind,.graph)|map(
      .[0].kind as $id |
      ($answers[0].rows|map(select(.[0]==($id|tonumber)))|first) as $row |
      ("token_id:"+($row[1]|tostring)) as $expected |
      if any(.[];.n>.capacity) then error("undersized graph") else . end |
      stats + {graph:.[0].graph,capacity:.[0].capacity,
         correct:(map(select(.pred==$expected))|length),
         expected:$expected,muxrt_id:("token_id:"+($row[3]|tostring))}))
