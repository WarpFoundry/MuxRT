# One serial reference per prompt, two orders sharing the same two slots.
def valid:
    (.token_ids | type=="array" and length==3 and
        all(.[]; type=="number" and .>=0 and floor==.)) and
    (.token_logprobs | type=="array" and length==3 and
        all(.[]; type=="number" and isfinite and .<=0));
def progress($n; $cap):
    [.trace[] | select(.phase=="prefill") | .resources.cached_tokens] as $ends |
    ([0]+$ends) as $points |
    ($ends|length)>1 and $ends[-1]==$n and
    all($ends[]; type=="number" and .==floor) and
    all(range(1; $points|length); . as $i |
        ($points[$i]-$points[$i-1]) | .>0 and .<=$cap) and
    [.trace[].phase]==([$ends[]|"prefill"]+["decode","decode"]) and
    [.trace[]|select(.phase=="decode")|.resources.cached_tokens]==[$n+1,$n+2] and
    any(.trace[]; .phase=="prefill" and .batch_width==2);
if (.base|length)!=8 or (.cases|length)!=8 or
   any(.cases[]; (.length|type!="number" or .!=floor or .<=1) or
       (.cap|type!="number" or .!=floor or .<1) or .cap>=.length) or
   any(.base[];valid|not) or (.pairs|length)!=16 or
   (.pairs|map(.id|tonumber)|sort)!=[range(16)]
then error("incomplete two-slot run") else . end |
. as $capture |
[.pairs[] | (.id|tonumber)%8 as $i | $capture.cases[$i] as $case |
    if (.ok|valid) and progress($case.length; $case.cap)
    then {id,changed:(.ok!=$capture.base[$i])}
    else error("invalid fragment output or progress for request \(.id)") end] |
{requests:length,changed:map(select(.changed)|.id)}
