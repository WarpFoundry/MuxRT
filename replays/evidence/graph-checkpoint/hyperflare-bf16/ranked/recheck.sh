#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
paired=../installed-trial/bundle/paired/pt2/quality.json
for plan in rank fused; do
    quality=../source-contract/base/quality.json
    if [[ $plan == fused ]]; then quality=fused-quality.json; fi
    jq -es --slurpfile gate "$plan.json" --slurpfile native "$quality" \
        --slurpfile peer <(gzip -dc peer.jsonl.gz) --slurpfile service "$paired" \
        --arg a "$(gzip -dc "$plan.jsonl.gz"|sha256sum|cut -d' ' -f1)" \
        --arg b "$(gzip -dc peer.jsonl.gz|sha256sum|cut -d' ' -f1)" '
        .[:384] as $n | $peer[:384] as $p | $service[0].samples as $s | $gate[0] as $g |
        $g.ranking_sha256==[$a,$b] and length==768 and ($peer|length)==768 and
        .[384:]==($n|reverse) and [$n[][0][0]]==[$native[0].answers[].token] and
        [$p[]|[.token,.lp]]==[$s[]|[.peer,.peer_logprob]] and
        ([$p[]|select(.top[0][1]==.top[1][1])]|length)==$g.peer_ties and
        ([$n[]|select(.[0][1]==.[1][1])]|length)==$g.native_ties and
        [range(384)|select($p[.]!=$peer[767-.])|$s[.].id]==$g.peer_reverse_drift and
        [range(384) as $i | $s[$i] as $row | select($g.lost|map(.id)|index($row.id)) |
            select($n[$i][0][1] > ($n[$i][]|select(.[0]==$row.answer)|.[1])) | $row.id]==$g.strict_losses
    ' <(gzip -dc "$plan.jsonl.gz")
done
