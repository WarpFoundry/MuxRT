# Join wall-clock samples to the outer measured request intervals.
def median: sort | length as $n | if $n==0 then null else (.[($n-1)/2|floor]+.[$n/2|floor])/2 end;
($csv|split("\n")|map(select(length>0)|split(", ")|
    (.[0][:19]|strptime("%Y/%m/%d %H:%M:%S")|mktime) as $seconds |
    {ns:(($seconds-28800)*1e9+((.[0]|split(".")[1]|tonumber)*1e6)),
    sm:(.[1]|tonumber),mem:(.[2]|tonumber),power:(.[3]|tonumber),temp:(.[4]|tonumber),
    gpu:(.[5]|tonumber),vram:(.[6]|tonumber)})) as $samples |
map(select(.warmup==false)) |
map(. as $r| [$samples[] |select(.ns>=$r.begin_ns and .ns<$r.end_ns)])|add |
if length==0 then error("no hardware samples") else
{count:length,median_sm_mhz:(map(.sm)|median),min_sm_mhz:(map(.sm)|min),
 median_memory_mhz:(map(.mem)|median),peak_power_w:(map(.power)|max),
 peak_temp_c:(map(.temp)|max),peak_vram_mib:(map(.vram)|max),median_gpu_pct:(map(.gpu)|median)}
end
