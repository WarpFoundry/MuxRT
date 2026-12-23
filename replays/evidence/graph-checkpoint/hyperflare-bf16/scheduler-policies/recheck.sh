#!/usr/bin/env bash
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
panel=../../hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for policy in balanced throughput interactive; do
    cmp "${policy}1/peer.identity" "${policy}2/peer.identity"
done
cmp balanced1/peer.identity balanced3/peer.identity
for name in balanced1 throughput1 interactive1 interactive2 throughput2 balanced2 balanced3; do
    gzip -dc "$name/traces.jsonl.gz" >"$work/data"
    [[ $(wc -l <"$work/data") == 3 ]]
    if [[ $name == balanced3 ]]; then
        sed -n '1p' "$work/data" >"$work/first"
        sed -n '2p' "$work/data" >"$work/repeat"
        sed -n '3p' "$work/data" >"$work/quality"
        rc=0
        bash "$b/paired.sh" --require-reverse "$panel" "$q" "$work"/{first,repeat,quality} >"$work/live" || rc=$?
        [[ $rc == 1 ]]
        cmp "$work/live" live.json
    fi
    jq -ces --arg name "$name" --arg p "$(sha256sum <"$panel"|cut -d' ' -f1)" \
       --arg q "$(sha256sum <"$q"|cut -d' ' -f1)" --slurpfile labels "$q" '
        def valid: all([.local_logprob,.peer_logprob][]; type=="number" and isfinite and .<=0);
        . as [$a,$b,$scores] |
        if length!=3 or any(.[];.greedy_verified!=true or .clamps_before!=.clamps_after or
            .text_tokenizer_sha256!=$labels[0].tokenizer) or
            any([$a,$b][];.panel_sha256!=$p or .mode!="timing" or (.samples|length)!=30) or
            $scores.mode!=(if $name=="balanced3" then "quality" else "order" end) or
            $scores.panel_sha256!=$q or ($scores.samples|length)!=384 or
            any($scores.samples|to_entries[]; $labels[0].rows[.key] as $row | .value |
                .id!=$row.id or .answer!=$labels[0].letters[$row.answer] or
                .local!=.reverse.local or .peer!=.reverse.peer or
                (valid|not) or (.reverse|valid|not))
        then error("invalid capture") else $scores.samples end |
        {run:$name,local_correct:map(select(.local==.answer))|length,
         peer_correct:map(select(.peer==.answer))|length,
         lost:map(select(.peer==.answer and .local!=.answer)|.id),
         local_drift:map(select(.local_logprob!=.reverse.local_logprob)|.id),
         peer_drift:map(select(.peer_logprob!=.reverse.peer_logprob)|.id)}
    ' "$work/data" >>"$work/results"
done
cmp "$work/results" results.jsonl
