# Retain the raw results so placement and batch variants can be compared
# without treating a sampled or independently prepared core as the oracle.
def median: sort | if length!=5 then error("expected five rounds") else .[2] end;
def output: map([.round,.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
if length!=45 or ($base|length)!=45 or output!=($base|output)
then error("prompt, ID or score drift") else . end |
to_entries | map(
  .key as $i | .value | .result as $r | ($i%9) as $slot |
  if .engine!="probe-muxrt" or .round!=($i/9|floor) or .warmup!=($slot<6)
    or .sample!=(if $slot<6 then $slot else $slot+3*.round end)
    or .prompt!=$panel[0].samples[.sample].prompt or
    ([$r.arrival_ns,$r.ids,$r.token_logprobs]|any(length!=16))
    or any($r.ids[];type!="number" or floor!=. or .<0 or .>=248320)
    or any($r.token_logprobs[];type!="number" or isfinite==false or .>0)
    or any([$r.device_prefill_ns,$r.device_decode_ns,$r.arrival_ns[]][];type!="number" or .<=0)
    or any(range(1;16);. as $j|$r.arrival_ns[$j]<=$r.arrival_ns[$j-1])
  then error("bad service result") else . end
) | map(select(.warmup==false)) | group_by(.prompt|length) |
if (map(.[0].prompt|length))!=[16,128,512] then error("prompt buckets") else
map({tokens:(.[0].prompt|length),
     device_prefill_ms:(map(.result.device_prefill_ns/1e6)|median),
     ttft_ms:(map(.result.arrival_ns[0]/1e6)|median),
     decode_ms:(map(.result.arrival_ns| (.[15]-.[0])/1e6)|median),
     decode_tps:(map(.result.arrival_ns| 15e9/(.[15]-.[0]))|median)})
end
