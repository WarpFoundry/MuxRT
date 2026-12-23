# Verify every prefix, including cumulative scores and the position of the
# next input. The final generated token is not written back to the cache.
def matches($full;$n;$count):
    .position==($n+$count-1) and .token_ids==$full.token_ids[:$count] and
    (if $scored then .token_logprobs==$full.token_logprobs[:$count] else true end);
. as $rows | [16,128,512,513,1009] as $sizes |
if length!=4*($sizes|length) then error("missing replies") else
{model:$model,worker_sha256:$worker,scored:$scored,
 samples:[range($sizes|length) as $i | ($i*4) as $j | $sizes[$i] as $n |
    $rows[$j].ok as $full |
    if ($full.token_ids|type=="array" and length==16 and
        all(.[];type=="number" and isfinite and floor==. and .>=0)) and
       (if $scored then ($full.token_logprobs|type=="array" and length==16 and
        all(.[];type=="number" and isfinite and .<=0)) else true end) and
       ($rows[$j+1].partial|matches($full;$n;1)) and
       ($rows[$j+2].partial|matches($full;$n;8)) and
       $rows[$j+3].ok==$full
    then {length:$n,full:$full,first:$rows[$j+1].partial,second:$rows[$j+2].partial,
          resumed:$rows[$j+3].ok}
    else error("resume mismatch at input length \($n)") end]}
end
