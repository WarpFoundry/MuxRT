#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
gzip -dc allout.gz | jq -es --slurpfile q ../window-service/fixed/paired/pt2/quality.json '
  . as $r|length==768 and ($q[0].samples|length)==384 and
  all(range(384); $r[2*.].ok==$r[2*.+1].ok and
       $r[2*.].ok=={token_ids:[$q[0].samples[.].local],token_logprobs:[$q[0].samples[.].local_logprob]})'
gzip -dc before.gz checked.gz | jq -es '
  .[:52] as $old | .[52:] as $now |
  def changes($a; field):
    [range(0;52;4) as $i|range(1;4) as $j|select(($a[$i].ok|field)!=($a[$i+$j].ok|field))]|length;
  length==174 and all(.[];(.ok.token_ids|length)==3 and (.ok.token_logprobs|length)==3) and
  changes($old;.token_ids)==4 and changes($old;.token_logprobs)==33 and
  all(range(0;52;4);$old[.]==$now[.]) and changes($now;.)==0 and
  all(range(52;62);$now[.]==$now[52]) and
  all(range(62;122;4);. as $i|all(range(1;4);$now[$i]==$now[$i+.]))'
jq -e '.requests==16 and .changed==[]' slots.json
jq -e '.requests==175 and .changed==[] and .scores==[]' windows.json
gzip -dc portable.gz | jq -es '
    . as $r | length==52 and all(.[]; (.ok.token_ids|length)==3 and (.ok.token_logprobs|length)==3) and
    all(range(0;52;4);. as $i|all(range(1;4);$r[$i]==$r[$i+.]))'
