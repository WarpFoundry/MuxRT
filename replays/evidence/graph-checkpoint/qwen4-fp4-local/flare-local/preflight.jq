# Screen a single-rank Flare inspect --all --json result before starting a server.
def permits($field; $target):
  .ranges[$field] as $range |
  if $range==null then .[$field]==$target
  else ($range.min|type)=="number" and ($range.max|type)=="number"
    and $range.min<=$target and $target<=$range.max end;
# GraphKind values in Flare runtime_core.proto for the three required phases.
def phase: {init:1,prefill:4,decode:5}[.kind];
def plain($by_name):
  .speculation_enabled==false and .draft_source=="NO_DRAFT" and
  (.draft_tokens==null or .draft_tokens==0) and
  (.verify_tokens==null or .verify_tokens==0) and
  $by_name[.name].draft_cursor==null;
if length!=1 then error("expected one inspection") else .[0] end |
.ranks[0].execution_graphs as $graphs |
.contract.model_contract.graphs as $contract |
if .core.signatures_verified!=true or (.ranks|length)!=1 or
   ($graphs|type)!="array" or ($graphs|length)==0 or
   ($contract|type)!="array" or
   any($graphs[]; (.name|type)!="string" or .name=="") or
   ($graphs|map(.name)|unique|length)!=($graphs|length) or
   ($contract|map(.graph)|sort)!=($graphs|map(.name)|sort)
then error("expected verified single-rank graphs matching the model contract") else . end |
INDEX($contract[]; .graph) as $by_name |
if any($graphs[]; phase!=null and phase!=$by_name[.name].kind)
then error("execution phase disagrees with model contract") else . end |
.sampling_defaults as $s |
{
  core_id:.core.core_id,
  modes:($graphs|group_by(.kind)|map({kind:.[0].kind,count:length,
    requires_speculation:(map(.speculation_enabled)|unique),sampling:(map(.sampling_mode)|unique)})),
  missing_plain_graphs:([ "init","prefill","decode" ] | map(. as $kind |
    select(any($graphs[]; .kind==$kind and
      plain($by_name))|not))),
  unavailable_sampling:({temperature:1,top_k:1,top_p:1}|to_entries|
    map(. as $item|select(($s|permits($item.key;$item.value))|not))|from_entries)
} | .eligible_for_live_check=(.missing_plain_graphs==[] and .unavailable_sampling=={})
