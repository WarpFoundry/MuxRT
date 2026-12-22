#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 1 16 256 512; do
    gzip -dc "$n.jsonl.gz" | jq -sc '
        if length!=768 or .[:384]!=(.[384:]|reverse) or
           any(.[];(.ok.token_ids|length)!=1 or (.ok.token_logprobs|length)!=1)
        then error("missing or unstable replay") else .[:384]|map(.ok) end' >"$work/$n"
    jq -en --argjson rows "$n" --slurpfile result "$work/$n" \
       --slurpfile a ../bundle-check/trial/paired/pt2/quality.json \
       --slurpfile b ../prefill-replay/trial/paired/pt2/quality.json \
       --slurpfile s ../graphs/reloaded.json '
        [$result[0],$a[0].samples,$b[0].samples,$s[0].samples] | transpose |
        map(. as [$r,$x,$y,$z] |
            if $x.id!=$y.id or $x.id!=$z.id or $x.answer!=$y.answer then error("misaligned") else
            {id:$x.id, correct:($r.token_ids[0]==$x.answer), changed:($r.token_ids[0]!=$y.local),
             score:($r.token_logprobs[0]!=$y.local_logprob),
             required:([$x.peer,$y.peer,$z.token]|index($x.answer)!=null)} end) |
        {rows:$rows,correct:map(select(.correct))|length,changed:map(select(.changed))|length,
         scores:map(select(.score))|length,lost:map(select(.required and (.correct|not))|.id)}'
done
cmp "$work/256" "$work/512"
