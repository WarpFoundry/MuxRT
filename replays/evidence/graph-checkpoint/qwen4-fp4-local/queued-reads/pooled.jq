def median:
  if length!=20 then error("expected four runs of five rounds") else
    sort | (.[9]+.[10])/2
  end;
map(select(.warmup==false)) | group_by(.prompt|length) |
map({tokens:(.[0].prompt|length),
     device_prefill_ms:(map(.result.device_prefill_ns/1e6)|median),
     ttft_ms:(map(.result.arrival_ns[0]/1e6)|median),
     decode_ms:(map(.result.arrival_ns| (.[15]-.[0])/1e6)|median),
     decode_tps:(map(.result.arrival_ns| 15e9/(.[15]-.[0]))|median)})
