def schedule:
  [range(12) as $i |
   if $mode=="edge" then
     (if $i%2==0 then 128,129 else 129,128 end) as $n |
     ("other","same","flat","suffix") as $kind | [$kind,$i,$n]
   elif $mode=="wide" then
     (if $i%2==0 then 129,256,257,512 else 512,257,256,129 end) as $n |
     ("flat","cycle") as $kind | [$kind,$i,$n]
   else error("mode") end];
def capacity: if .==2043 then 128 elif .==2121 then 256 elif .==2397 or .==2321 then 512 else error("shape") end;
def summary:
  . as $g |
  def firstchange($k):
    [range($g[0].loads|length) as $i|select(($g|map(.[$k][$i])|unique|length)>1)|$i][0];
  {tokens:.[0].n,kind:.[0].kind,graph_nodes:.[0].path,
   requests:length,vectors:(map(.top)|unique|length),winners:(map(.pred)|unique|length),
   distinct_counts:(map(.loads)|unique|length),distinct_sets:(map(.sets)|unique|length),
   first_count_change:firstchange("loads"),first_set_change:firstchange("sets"),
   first_layer:(map(.loads[0])|unique),
   equal_count_changed_set:[range(($g[0].loads|length)) as $i|
     select(($g|map(.loads[$i])|unique|length)==1 and ($g|map(.sets[$i])|unique|length)>1)|$i],
   same_set_different_scores:(group_by(.sets)|map(select((map(.top)|unique|length)>1))|length)};
if map([.kind,.repeat,.n])!=schedule or any(.[];
    .cache!=0 or .drafts!=0 or (.top|length)!=5 or .score!=.top[.pred] or .score!=(.top|map(.)|max) or
    (.path|length)!=(.launches//1) or (.path|map(.[1]|capacity)|add)<.n or
    (.loads|length)!=40*(.path|length) or (.loads|length)!=(.sets|length) or
    (.loads|length)!=(.stale|length) or any(.stale[];.!=0) or
    (.loads|add)*1769472!=.bytes or any(.sets[];test("^[0-9a-f]{64}$")|not))
then error("schedule, graph, pool or transfer mismatch") else . end |
{requests:length,submissions:(map(.loads|add)|add),
 groups:(group_by(.path,.n,.kind)|map(summary))}
