#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
jq -ne --slurpfile lengths ../matrix-routes/lengths.json \
    --slurpfile first <(jq -s add ../gb206-replay/first-{questions,holdout}.json) \
    --slurpfile second <(jq -s add ../gb206-replay/second-{questions,holdout}.json) \
    --slurpfile native <(jq -s 'map(.rows)|add' ../routed-batches/{questions,holdout}-tokens.json) '
    ($lengths[0]|add) as $lens |
    ($lens|map(first)) as $ids |
    if ($ids|length)!=768 or ($ids|unique|length)!=768 or
        any([$first,$second,$native][];length!=1 or (.[0]|map(first))!=$ids)
    then error("unaligned panels") else . end |
    [range(768) as $i | $lens[$i][1] as $n |
      $first[0][$i][1] as $a | $second[0][$i][1] as $b |
      $native[0][$i] as $row |
      {max_tokens:(if $n<=128 then 128 elif $n<=256 then 256 elif $n<=512 then 512 else 2048 end),
       changed:($a!=$b),miss:($a==$row[1] and $b==$row[1] and $row[3]!=$row[1])}] |
    group_by(.max_tokens)|map({max_tokens:.[0].max_tokens,questions:length,
        changed_ids:(map(select(.changed))|length),missed_both:(map(select(.miss))|length)})'
