# jq -s --slurpfile q quality.json -f head.jq head.jsonl
($q[0].answers|length) as $n |
.[:$n] as $a |
if $n==0 or length!=2*$n or .[$n:]!=($a|reverse)
   or ($a|map(.[0]))!=[$q[0].answers[].token]
   or any($a[]; length!=5 or .[3]<1 or any(.[];type!="number" or .<0 or .!=floor))
then error("incomplete, unstable or inconsistent audit") else . end |
{panel_sha256:$q[0].panel_sha256,rows:$n,
 rounded_changes:([$a[]|select(.[0]!=.[1])]|length),
 raw_changes:([$a[]|select(.[0]!=.[2])]|length),
 ties:([$a[]|select(.[3]>1)]|length),
 changed_logits:([$a[][4]]|add)}
