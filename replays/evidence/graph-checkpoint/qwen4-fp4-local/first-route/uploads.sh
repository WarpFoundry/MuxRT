#!/usr/bin/env bash
# Group H2D transfers by input length, service phase and copy size.
# Pass one arm's client JSONL as argument and the worker TSV on stdin.
set -euo pipefail
export LC_ALL=C
awk 'NR==FNR {s[$1]=$3;first[$1]=$4;stop[$1]=$5;n[$1]=$2;next}
     $5=="@copy" && $4==1 {
         for(i in s) if($1>=s[i] && $2<=stop[i]) {
             print n[i],($2<=first[i]?"prefill":"decode"),$3
         }
     }' <(jq -r 'select(.warmup==false)|.result as $r|
    [.sample, (.prompt|length),$r.start_mono_ns,($r.start_mono_ns+$r.arrival_ns[0]),
     ($r.start_mono_ns+$r.arrival_ns[-1])]|@tsv' "$1") - |
    sort -k1,1n -k2,2 -k3,3n | uniq -c | awk '{print $2,$3,$4,$1}'
