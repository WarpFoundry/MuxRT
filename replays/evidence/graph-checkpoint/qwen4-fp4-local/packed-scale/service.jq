# Input order is base1, base2, candidate1, candidate2. Each process
# receives the same five rounds. Pair matching round and sample IDs.
def median: sort | if length!=10 then error("expected ten requests") else (.[4]+.[5])/2 end;
def times:
  {prefill:(.result.device_prefill_ns/1e6),ttft:(.result.arrival_ns[0]/1e6),
   decode:(.result.arrival_ns | 15e9/(.[15]-.[0]))};
def stats: {prefill_ms:map(.prefill)|median,ttft_ms:map(.ttft)|median,tokens_s:map(.decode)|median};
map(select(.warmup==false)) |
if length!=60 then error("expected four runs") else . end |
[range(30) as $i | .[$i] as $b | .[$i+30] as $c |
 if [$b.round,$b.sample,$b.prompt]!=[$c.round,$c.sample,$c.prompt] then error("mismatched pair") else
 {tokens:($b.prompt|length),base:($b|times),candidate:($c|times)} end] |
group_by(.tokens) |
map({tokens:.[0].tokens,base:map(.base)|stats,candidate:map(.candidate)|stats,
     lower_ttft:map(select(.candidate.ttft<.base.ttft))|length,
     paired_ttft_ms:map(.candidate.ttft-.base.ttft)|median})
