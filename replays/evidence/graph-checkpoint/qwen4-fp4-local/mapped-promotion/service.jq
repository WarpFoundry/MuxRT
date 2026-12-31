# Compare complete restarts of the two MuxRT builds in the same order.
def measured: map(select(.engine=="muxrt" and .warmup==false));
def key: [.round,.sample,.prompt,.result.ids,.result.token_logprobs];
def median: if length==5 then sort[2] else error("rounds") end;
($base|measured) as $a | measured as $b |
if ($a|length)!=15 or ($a|map(key))!=($b|map(key))
then error("changed MuxRT samples") else . end |
[range(15) as $i |
 {tokens:($a[$i].prompt|length),round:$a[$i].round,
  control_ms:($a[$i].result.arrival_ns[0]/1e6),
  mapped_ms:($b[$i].result.arrival_ns[0]/1e6)}] |
group_by(.tokens) |map({
 tokens:.[0].tokens,control_ms:(map(.control_ms)|median),
 mapped_ms:(map(.mapped_ms)|median),faster:map(select(.mapped_ms<.control_ms))|length})
