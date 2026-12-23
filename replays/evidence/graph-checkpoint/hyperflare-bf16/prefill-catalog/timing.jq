# Compare the new worker against the original peer in the same import,
# round, length and phase. This historical comparison is not a live pairing.
def measures:
  [.pt2,.onnx] | [to_entries[] | .key as $graph |
    .value.runs | to_entries[] | .key as $round | .value[] |
    . + {graph:$graph,round:$round}];
map(measures) |
if length!=2 or (map(length)!=[12,12]) or
   (map(map([.graph,.round,.tokens]))|unique|length)!=1
then error("unmatched runs") else . end |
[transpose[] | . as [$old,$current] |
  ("first_ms","decode15_ms") as $phase |
  {path:["pt2","onnx"][$old.graph],round:($old.round+1),tokens:$old.tokens,phase:$phase,
   mux:$current.local[$phase],baseline:$old.peer[$phase],diagnostic:$current.peer[$phase]}] |
if all(.[]; [.mux,.baseline,.diagnostic]|all(.[];type=="number" and isfinite and .>0))
then {checks:length,original_misses:map(select(.mux>.baseline)),live_misses:map(select(.mux>.diagnostic))}
else error("invalid latency") end
