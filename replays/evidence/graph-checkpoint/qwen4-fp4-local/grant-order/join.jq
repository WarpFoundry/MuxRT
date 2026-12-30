if length!=87 or length!=($req|length) then error("missing response") else
to_entries[]|$req[.key] as $r|.value|
if .error or .verified_positions!=$r.max_new_tokens or .verified_width!=248320
then error("grant replay failed for "+($r.id|tostring)+": "+(.|tostring))
else {split:$r.split,id:$r.id,step:$r.step,length:($r.input_ids|length),
      token_ids,logits,verified_positions,verified_width} end end
