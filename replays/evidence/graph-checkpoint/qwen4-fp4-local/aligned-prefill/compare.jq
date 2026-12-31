def median: sort|length as $n | (.[($n/2|floor)] + .[(($n-1)/2|floor)])/2;
def summary:
  {count:length,median_control_ms:map(.control_ms)|median,
   median_trial_ms:map(.trial_ms)|median,
   faster:map(select(.trial_ms<.control_ms))|length,
   median_control_hits:map(.control_hits)|median,
   median_trial_hits:map(.trial_hits)|median};
$lengths[0][0] as $seq |
if ($seq|map(first))!=($labels[0].rows|map(first)) or
   any([$trial,$control][];length!=405 or any(.[];.loads!=0 or (.hits|type!="number" or .<0)))
then error("invalid sequence") else
[range(384) as $i | $trial[$i+21] as $t | $control[$i+21] as $c |
 {tokens:$seq[$i][1],trial_ms:$t.ms[0],control_ms:$c.ms[0],
  trial_hits:$t.hits,control_hits:$c.hits}] |
{all:summary,short:map(select(.tokens<=128))|summary,long:map(select(.tokens>128))|summary,
 timing_requests_with_different_tokens:[range(21) as $i|select($trial[$i].token_ids!=$control[$i].token_ids)|$i]}
end
