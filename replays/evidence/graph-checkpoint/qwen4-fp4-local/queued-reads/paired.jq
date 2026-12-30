# Process pairs and sample IDs are fixed by the recorded launch order.
def median: sort | length as $n | (.[($n-1)/2|floor]+.[$n/2|floor])/2;
def observations:
  map(select(.warmup==false)|{sample,round,prompt,
    ttft:.result.arrival_ns[0],decode:(.result.arrival_ns[15]-.result.arrival_ns[0])});
def changes:
  .[0] as $before | .[1] as $after |
  if ($before|length)!=15 or ($after|length)!=15 or
     ($before|map([.sample,.round,.prompt]))!=($after|map([.sample,.round,.prompt]))
  then error("unmatched observation") else
  range(15) as $i | {
    tokens:($before[$i].prompt|length),
    ttft:($after[$i].ttft-$before[$i].ttft),
    decode:($after[$i].decode-$before[$i].decode)
  } end;
def stats: {samples:length,faster:map(select(.<0))|length,median_delta_ms:(median/1e6)};
[ [($b3|observations),($q1|observations)],
  [($b4|observations),($q2|observations)],
  [($b5|observations),($q3|observations)],
  [($b6|observations),($q4|observations)] | changes ] |
group_by(.tokens) | map({tokens:.[0].tokens,ttft:(map(.ttft)|stats),decode_interval:(map(.decode)|stats)})
