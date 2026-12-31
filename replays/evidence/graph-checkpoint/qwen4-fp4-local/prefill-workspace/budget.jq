# Independent trace windows. Compute each scenario before taking the median.
def median: sort | .[2];
def ms: (./1000|round)/1000;
def scenario($factor): .window - .work * (1 - 1/$factor);
if length != 90 or any(to_entries[]; .key != .value[0] or (.value|length)!=15)
then error("expected a complete activity trace") else . end |
[range(3) as $k |
 [.[range(51+$k;90;9)] | {tokens:.[1],window:.[5],dense:(.[9]+.[10]),routed:.[11]} |
    .work=(.dense+.routed)] as $rows |
 $rows[0].tokens as $tokens |
 [$ref[0].device_prefill.buckets[] | select(.prompt_tokens==$tokens) | .flare_ns] as $targets |
 if ($targets|length)!=1 or ($targets[0]|type)!="number" or $targets[0]<=0
    or any($rows[]; .tokens!=$tokens or .dense<=0 or .routed<=0 or .work>.window)
 then error("invalid budget inputs") else . end |
 $targets[0] as $target |
 {tokens:$tokens, historical_flare_ms:($target|ms),
  window_ms:($rows|map(.window)|median|ms),
  without_dense_ms:($rows|map(.window-.dense)|median|ms),
  without_routed_ms:($rows|map(.window-.routed)|median|ms),
  both_3x_ms:($rows|map(scenario(3))|median|ms),
  both_4x_ms:($rows|map(scenario(4))|median|ms),
  required_factors:[$rows[] |
    if .window <= $target then 1
    elif .window-.work >= $target then null
    else (.work/($target-.window+.work)*100|ceil)/100 end]}]
