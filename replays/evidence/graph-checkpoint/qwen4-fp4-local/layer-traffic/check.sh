#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
report(){ jq -es --slurpfile records ../gb206-replay/graph-precision.json -f report.jq; }
for name in first second third;do
    gzip -dc "$name.jsonl.gz" |report|cmp - "$name.json"
done
gzip -dc first.jsonl.gz >"$tmp/rows"
for change in '.[0].bytes+=1769472' '.[0].nodes=0' '.[0].loads[0]=0' '.[0].drafts=1' 'del(.[0])';do
    if jq -cs "$change|.[]" "$tmp/rows"|report >/dev/null 2>&1;then exit 1;fi
done
# Exercise the time boundaries separately from score aggregation.
awk 'BEGIN{for(i=1;i<=96;i++)print i*1000,i*1000+999}' >"$tmp/windows"
awk 'BEGIN{for(i=1;i<=96;i++)for(j=1;j<=40;j++){
  t=i*1000+j*10;print t,"route";print t+1,"copy",1769472;print t+2,"gather"
  if(j<40){print t+3,"copy",3538944;print t+4,"gather"}
}}' >"$tmp/timeline"
awk -f count.awk "$tmp/windows" "$tmp/timeline"|awk '
  NF!=40||$40!=1{exit 1}
  {for(i=1;i<40;i++)if($i!=3)exit 1}
  END{if(NR!=96)exit 1}'
for edit in '1d' '2s/1769472/100/' '3d' '5a1015 copy 1769472';do
    sed "$edit" "$tmp/timeline" >"$tmp/bad"
    if awk -f count.awk "$tmp/windows" "$tmp/bad" &>/dev/null;then exit 1;fi
done
gzip -dc {first,second,third}.jsonl.gz |jq -es -f pooled.jq|cmp - pooled.json
for name in min copy;do
    gzip -dc "$name.jsonl.gz" |jq -es '
        if length!=96 or any(.[]; .cache!=0 or .drafts!=0 or .bytes%1769472!=0)
        then error("incomplete pilot") else . end |
        group_by(.nodes,.n,.kind) |
        map({nodes:.[0].nodes,tokens:.[0].n,kind:.[0].kind,requests:length,
             vectors:(map(.top)|unique|length)})' >"$tmp/$name"
done
jq -s . "$tmp/min" "$tmp/copy"|cmp - pilots.json
