#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -en --slurpfile base ../first-route/first.json --slurpfile plan a16.json '
  ($base[0]|del(.routing.prefill_activation))==$plan[0] and
  $base[0].routing.prefill_activation=="nvfp4_except_last_layer"' >/dev/null
for arm in n1 w1 a16first grouped grouped2 a16second;do
    base=../first-route/first5
    case "$arm" in a16first|grouped|grouped2|a16second) base=a16first ;; esac
    gzip -dc "$arm.jsonl.gz" | jq -es --slurpfile base <(gzip -dc "$base.jsonl.gz") \
        --slurpfile panel ../../hyperflare-baseline/samples.json -f timing.jq | cmp - "$arm.json"
done
for s in questions holdout;do
    jq -e --slurpfile summary "$s-compare.json" --slurpfile ref "../local-greedy/$s.json" '
      $summary[0] as $stats | $ref[0] as $local |
      .rows as $r |
      .diagnostic==true and .split==$stats.split and .split==$local.split and
      .columns==["id","expected","a4","a16"] and
      $local.panel_sha256==$stats.panel_sha256 and
      $stats.control.responses_sha256==$local.muxrt_responses_sha256 and
      ($r|length)==384 and ($r|map(.[0])|unique|length)==384 and
      all($r[];length==4 and all(.[];type=="number" and floor==. and .>=0 and .<248320)) and
      ([$r[]|select(.[2]==.[1])]|length)==$stats.control.overall.correct and
      ([$r[]|select(.[3]==.[1])]|length)==$stats.candidate.overall.correct and
      ([$r[]|select(.[2]==.[3])]|length)==$stats.unchanged and
      ([$r[]|select(.[2]==.[1] and .[3]!=.[1])]|length)==$stats.lost and
      ([$r[]|select(.[3]==.[1] and .[2]!=.[1])]|length)==$stats.gained and
      ([$r[]|select(.[2]!=.[1] and .[3]!=.[1] and .[2]!=.[3])]|length)==$stats.changed_incorrect and
      ([$r[]|. as $item|select($local.lost|index($item[0]))] as $lost |
       ($lost|length)==($local.lost|length) and ($lost|length)==.known_local_only and
       all($lost[];.[2]!=.[1]) and
       [$lost[]|select(.[3]!=.[1])|.[0]]==.still_missed)
    ' "$s-tokens.json" >/dev/null
done
for s in questions holdout;do
    jq -e --slurpfile before "$s-compare.json" '
      .candidate==.control and .candidate==$before[0].candidate and
      .panel_sha256==$before[0].panel_sha256 and .split==$before[0].split and
      .unchanged==384 and .lost==0 and .gained==0 and .changed_incorrect==0
    ' "group-$s-compare.json" >/dev/null
done
