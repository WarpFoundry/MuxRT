# Input is one {models, metrics, model} snapshot. Keep counter values as
# decimal strings so even a one-count change survives JSON serialization.
(.metrics|split("\n")|map([scan("\\S+")])) as $lines |
.model as $name |
[.models.data[] | select(.id==$name)] |
if length!=1 then error("expected one matching model") else .[0] end |
.flare as $f |
def permits($key;$v):
    $f.sampling_ranges[$key] as $r |
    if $r==null then $f.sampling_defaults[$key]==$v else
        ($r.min|type)=="number" and ($r.max|type)=="number" and $r.min<=$v and $v<=$r.max end;
($ARGS.named.profile == "local-flare") as $local |
(if $local then "Qwen4-35B-A3B-FP4-Local" else "nvidia/Qwen4-35B-A3B-FP4-Local" end) as $root |
if .root!=$root or ($local and .max_model_len!=2048) or $f.vocab_size!=248320 or $f.max_concurrency!=1
then error("wrong model or service geometry")
elif (permits("top_k";1) and permits("temperature";1) and permits("top_p";1))|not
then error("server cannot honor the requested greedy settings")
elif ($f.sampling_defaults | .min_p!=0 or .repetition_penalty!=1 or .presence_penalty!=0 or .frequency_penalty!=0)
then error("non-neutral or missing sampling defaults")
else . end |
def counter($key):
    [$lines[] | select(.[0]==$key)] |
    if length!=1 or (.[0]|length)!=2 or (.[0][1]|test("^[0-9]+$")|not)
    then error("missing, duplicate or malformed metric "+$key) else .[0][1] end;
if counter("flare_speculative_draft_tokens")!="0" then error("drafts enabled") else . end |
{model:.id,root,max_model_len,profile:$f,
 clamps:(["temperature","top_k","top_p","min_p","repetition_penalty","presence_penalty","frequency_penalty"] |
    map({key:.,value:counter("flare_sampling_parameter_clamped_total{parameter=\""+.+"\"}")})|from_entries)}
