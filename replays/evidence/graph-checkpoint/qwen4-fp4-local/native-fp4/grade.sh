#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for split in questions holdout;do
    jq -e --slurpfile key "../routed-batches/$split-tokens.json" \
          --slurpfile first "../gb206-replay/first-$split.json" \
          --slurpfile second "../gb206-replay/second-$split.json" '
        $key[0] as $k |
        (if $k.split=="development" then .[:384] else .[384:] end) as $p |
        if ($p|length)!=384 or any([$p,$first[0],$second[0]][];map(.[0])!=($k.rows|map(.[0])))
        then error("panel mismatch") else
        [range(384) as $i | $k.rows[$i][1] as $right |
          {id:$p[$i][0],correct:($p[$i][1]==$right),first:($first[0][$i][1]==$right),
           second:($second[0][$i][1]==$right)}] |
        {split:$k.split,muxrt:map(select(.correct))|length,
         flare1:map(select(.first))|length,flare2:map(select(.second))|length,
         missed_both:map(select(.first and .second and (.correct|not))|.id)}
        end' answers.json
done
