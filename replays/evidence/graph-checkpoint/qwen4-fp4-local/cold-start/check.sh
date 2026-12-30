#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -e 'map([.arm,.label])==[["control","c1"],["verified","v1"],["verified","v2"],["control","c2"]]
    and all(.[];.import_ns>0)' results.json >/dev/null
for label in c1 v1 v2 c2;do
    gzip -dc "$label.jsonl.gz" |
      jq -es --arg label "$label" --slurpfile stats results.json \
        --slurpfile base <(gzip -dc ../routed-batches/grouped.jsonl.gz) '
        def replies: map([.sample,.warmup,.prompt,.result.ids,.result.token_logprobs]);
        ($stats[0][]|select(.label==$label)) as $s |
        length==9 and replies==($base[:9]|replies) and
        .[0].result.arrival_ns[0]==$s.first_token_ns and .[0].elapsed_ns==$s.request_ns and
        all(.[];(.result.arrival_ns|length)==16 and .result.arrival_ns[0]>0 and
            .result.arrival_ns[-1]<=.elapsed_ns)' >/dev/null
done
