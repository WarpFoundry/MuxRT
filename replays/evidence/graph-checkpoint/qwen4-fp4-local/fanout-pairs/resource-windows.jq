# Match each process tree to its measured interval on CLOCK_MONOTONIC.
if ($rows|length)!=90 then error("expected five pairs") else . end |
group_by(.root)|sort_by(.[0].mono_ns)|
if length!=10 then error("expected ten roots") else . end |
to_entries |map(.key as $i | .value as $tree |
    $rows[$i*9+6] as $first |$rows[$i*9+8].result as $last |
    $first.result.start_mono_ns as $start |
    ($last.start_mono_ns+$last.arrival_ns[15]) as $end |
    [$tree[] | select(.mono_ns>=$start and .mono_ns<=$end and .rss!=null and .vram>0)] as $samples |
    if ($samples|length)==0 or $tree[0].mono_ns>$start or any($tree[];.gpu!="GPU-0")
    then error("resource coverage at arm \($i)") else
    {arm:$i,round:$first.round,engine:$first.engine,count:($samples|length),
     peak_rss:($samples|map(.rss)|max),peak_swap:($samples|map(.swap)|max),
     peak_vram:($samples|map(.vram)|max)}
    end)
