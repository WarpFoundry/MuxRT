if length!=384 or any(.[];
    .error!=null or (.token_ids|length)!=1 or (.logits|length)!=1 or
    (.logits[0]|type!="number" or (isfinite|not)) or
    (.token_ids[0]|type!="number" or .<0 or .>=248320 or floor!=.))
then error("expected 384 one-token results")
else map(.token_ids[0]) end
