def token: type=="string" and test("^token_id:(0|[1-9][0-9]{0,5})$") and (split(":")[1]|tonumber)<248320;
def score: type=="number" and isfinite and .<=0;
def valid:
  (.pred|token) and (.score|score) and (.top|type=="object" and length==5 and
    (to_entries|all(.[];(.key|token) and (.value|score)))) and
    .top[.pred]==.score and (.top|map(.)|max)==.score;
def capacity:
  .nodes as $nodes |
  [128,256,512] | map(. as $n |
    ((if $n==512 then "terminal_" else "" end)+"prefill"+($n|tostring)+"-no-mtp") as $key |
    select($records[0][$key].kernel_nodes==$nodes)|$n) |
  if length!=1 then error("graph shape") else first end;
def summarize:
  . as $rows |
  [range(40) as $layer | select(($rows|map(.loads[$layer])|unique|length)>1)|$layer] as $vary |
  {kind:.[0].kind,n:.[0].n,requests:length,score_vectors:(map(.top)|unique|length),
   winners:(map(.pred)|unique|length),transfer_vectors:(map(.loads)|unique|length),
   first_variable_layer:$vary[0], variable_layers:($vary|length),
   same_traffic_different_scores:(group_by(.loads)|map(select((map(.top)|unique|length)>1))|length)};
[range(12) as $i | (if $i%2==0 then 128,129 else 129,128 end) as $n |
  ("other","same","flat","suffix") as $kind | [$kind,$i,$n]] as $expected |
if map([.kind,.repeat,.n])!=$expected or any(.[];
    (valid|not) or .cache!=0 or .drafts!=0 or (.ms|type!="number" or .<=0) or
    (.loads|type!="array" or length!=40 or any(.[];type!="number" or .<1 or .>256 or floor!=.)) or
    .loads[39]>8 or (.loads|add)*1769472!=.bytes or
    (.graph|type!="number" or .<1 or floor!=.) or .n>capacity or
    [.sorted,.scatter,.tiled]!=(if capacity==128 then [78,0,0] else [0,78,31] end))
then error("invalid schedule, capture or transfer accounting") else . end |
group_by(.graph) |map(
  if (map(.nodes)|unique|length)!=1 then error("inconsistent graph") else . end |
  {graph:.[0].graph,capacity:(.[0]|capacity),requests:length,
   groups:(group_by(.n,.kind)|map(summarize))}) |sort_by(.capacity)
