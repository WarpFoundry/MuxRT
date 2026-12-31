def median: if length==5 then sort[2] else error("expected five rounds") end;
def sample:
    select(.warmup==false) |
    {engine,round,tokens:(.prompt|length),ttft:(.result.arrival_ns[0]/1e6),
     decode:(15e9/(.result.arrival_ns[15]-.result.arrival_ns[0]))};
map(sample) | group_by([.tokens,.engine]) |
map(sort_by(.round) | if map(.round)!=[0,1,2,3,4] then error("schedule") else
    {tokens:.[0].tokens,engine:.[0].engine,
     ttft_ms:map(.ttft)|median,decode_tps:map(.decode)|median,
     ttft_range:(map(.ttft)|[min,max]),decode_range:(map(.decode)|[min,max])}
end)
