# Input is the archived MuxRT split. Each reference pass contains [question, token] pairs.
def valid: type=="number" and .==floor and .>=0 and .<248320;
def correct($column): map(select(.[1]==.[$column])|.[0]);
def compare($i;$j):
  correct($i) as $left | correct($j) as $right |
  {both_correct:($left-($left-$right)|length),left_only:($left-$right),right_only:($right-$left),
   different_ids:(map(select(.[$i]!=.[$j]))|length)};
(.rows|map(.[0])) as $ids |
if .columns!=["id","expected","a4","a16"] or (.rows|length)!=384 or
   (.rows|map(.[0])|unique|length)!=384 or any(.rows[];length!=4 or any(.[];valid|not)) or
   any([$first,$second][];
     length!=1 or (.[0]|map(.[0]))!=$ids or any(.[0][];length!=2 or (.[1]|valid|not)))
then error("incomplete or mismatched reference panels") else
 .split as $split | .rows as $rows |
 [range(384) as $i|$rows[$i]+[$first[0][$i][1],$second[0][$i][1]]] |
 {diagnostic:true,split:$split,questions:length,
  correct:{a4:(correct(2)|length),a16:(correct(3)|length),
    first:(correct(4)|length),second:(correct(5)|length)},
  repeated_losses_a16:([.[]|select(.[1]==.[4] and .[1]==.[5] and .[1]!=.[3])|.[0]]),
  repeated_losses_a4:([.[]|select(.[1]==.[4] and .[1]==.[5] and .[1]!=.[2])|.[0]]),
  first_vs_second:compare(4;5),first_vs_a16:compare(4;3),second_vs_a16:compare(5;3),
  first_vs_a4:compare(4;2),second_vs_a4:compare(5;2)}
end
