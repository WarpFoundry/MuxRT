# A round consists of one terminal response per model, in arbitrary order.
# The second round also contains an extra interrupted stream.
def require(test;message): if test then . else error(message) end;
$baseline[0] as $refs |
. as $events |
map(select(.id=="interrupt")) as $cancel |
map(select(.id!="interrupt")) as $complete |
($refs|length) as $n |
require($n>=2 and ($refs|map(.model)|unique|length)==$n and
        all($refs[]; .scored==true and (.model|type=="string" and length>0) and
            (.samples|map(.length))==[16,128,512,513,1009] and
            all(.samples[].full; (.token_ids|type=="array" and length==16 and all(.[]; type=="number" and .>=0 and floor==.)) and
                (.token_logprobs|type=="array" and length==16 and all(.[]; type=="number" and isfinite and .<=0))));
        "invalid baselines") |
require(($complete|length)==5*$n;"wrong completion count") |
require($events[$n].id=="interrupt" and $events[$n].delta.index==0;"no live stream before cancellation") |
require(([$cancel[]|select(.cancel_requested==true)]|length)==1 and
        ([$cancel[]|select(.error_kind=="cancelled")]|length)==1 and
        all($cancel[]; [.delta!=null,.cancel_requested==true,.error_kind=="cancelled"] |
                      map(select(.))|length==1);"invalid interruption") |
($cancel|map(select(.delta!=null))|map(.delta)) as $deltas |
($refs[0].samples[1].full) as $prefix |
([$deltas|length,16]|min) as $k |
require(($deltas|length)>0 and ($deltas|length)<256 and
        all($deltas|to_entries[]; .value.index==.key) and
        ($cancel|map(select(.delta!=null or .error_kind=="cancelled"))|last.error_kind)=="cancelled" and
        ($deltas|map(.token_id)|.[:16])==$prefix.token_ids[:$k] and
        ($deltas|map(.token_logprob)|.[:16])==$prefix.token_logprobs[:$k];
        "invalid stream prefix") |
[range(5) as $i | $refs[] as $ref |
   $ref.samples[$i] as $s |
   ($complete[($i*$n):(($i+1)*$n)]|map(select(.id==(($i|tostring)+"/"+$ref.model)))) as $hits |
   $hits[0] as $r |
   require(($hits|length)==1 and $r.error==null and $r.ok.token_ids==$s.full.token_ids
       and $r.ok.token_logprobs==$s.full.token_logprobs and ($s.full.token_ids|length)==16
       and ($s.full.token_logprobs|length)==16;"scores or IDs differ for "+$ref.model+" at "+($s.length|tostring)) |
   require($r.plan==$r.trace[0].plan and ($r.trace[0].compute[0]|startswith("cuda:")) and
       ($r.trace|length)>0 and $r.trace[0].phase=="prefill" and $r.trace[-1].phase=="decode"
       and all($r.trace[]; (.plan|startswith($ref.model+"@")) and (.compute|length)==1 and
          .compute==$r.trace[0].compute and .plan==$r.trace[0].plan);"unattributed trace") |
   {model:$ref.model,length:$s.length,plan:$r.trace[0].plan,device:$r.trace[0].compute[0]}] as $matches |
require(($matches|map(.device)|unique|length)==1 and ($matches|map(.plan)|unique|length)==$n;
        "unexpected placement") |
[range(1;5) as $i | $complete[($i*$n):(($i+1)*$n)] as $batch |
 select(($batch|map(.trace[0].dispatch_us)|max)<($batch|map(.trace[-1].finish_us)|min)) | $i] as $overlap |
require(($overlap|length)>0;"no shared service interval") |
{models:($refs|map(.model)),completed:($complete|length),positions:(16*($complete|length)),
 overlap_rounds:$overlap,cancelled_prefix:($deltas|length),lengths:($matches|map(.length)|unique)}
