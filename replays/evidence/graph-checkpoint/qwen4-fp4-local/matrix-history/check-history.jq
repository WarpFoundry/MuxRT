# Input is one response per request from the direct stream harness.
if length!=42 or ($requests|length)!=42 then error("history coverage") else . end |
to_entries | map(.key as $i | $requests[$i] as $request | .value |
    if .error!=null or .verified_width!=248320 or
       .verified_positions!=$request.max_new_tokens or
       (.token_ids|length)!=.verified_positions or (.logits|length)!=.verified_positions or
       any(.logits[]; type!="number" or (isfinite|not)) or
       any(.token_ids[]; type!="number" or floor!=. or .<0 or .>=248320)
    then error("recomputation failed at case \($i)") else
       [.token_ids,.logits,.verified_positions,.verified_width] end)
