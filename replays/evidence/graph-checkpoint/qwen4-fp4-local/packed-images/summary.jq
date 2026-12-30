def sum($k): map(.[$k])|add;
def total:
  {reads:sum(2),restores:sum(3),read_ns:sum(4),upload_ns:sum(5),restore_ns:sum(6),insert_ns:sum(7),input_blocks:sum(8)};
. as $runs |
($raw|split("\n")|map(select(length>0)|split(" ")|map(tonumber))) as $steps |
if ($steps|length)!=720 or length!=45 or any($steps[];length!=9 or any(.[]; .<0 or floor!=.)) then error("step count or counter") else
[range(45) as $i | $runs[$i] as $run |
  ($run.prompt|length) as $n | $steps[16*$i:16*($i+1)] as $s |
  if $s[0][0:2]!=[0,$n] or any(range(1;16);. as $j|$s[$j][0:2]!=[$n+$j-1,1]) then error("step offset") else
  {round:$run.round,warmup:$run.warmup,tokens:$n,prefill:($s[:1]|total),decode:($s[1:]|total)}
  end]
end
