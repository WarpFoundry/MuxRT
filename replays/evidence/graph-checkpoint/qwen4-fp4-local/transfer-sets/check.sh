#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for mode in edge wide;do
    gzip -dc "$mode.jsonl.gz" |jq -es --arg mode "$mode" -f report.jq|cmp - "$mode.json"
    gzip -dc "$mode.jsonl.gz" |jq -r '. as $r|range(.loads|length) as $i|[$r.loads[$i],$r.sets[$i]]|@tsv' |
      awk 'BEGIN{split("0 1 1 2 1 2 2 3 1 2 2 3 2 3 3 4",bits)}
        {n=0;for(i=1;i<=64;i++)n+=bits[index("0123456789abcdef",substr($2,i,1))]
         if(n!=$1 || n<1 || n>256 || (NR%40==0 && n>8))exit 1}'
done
awk 'NF!=40 || $40!=8 {exit 1} END{if(NR!=16)exit 1}' native.txt
for change in '.[0].stale[0]=1' '.[1].bytes+=1' '.[0].path=[]' 'del(.[0])';do
    if gzip -dc wide.jsonl.gz |jq -sc "$change|.[]" |
        jq -es --arg mode wide -f report.jq &>/dev/null;then exit 1;fi
done
