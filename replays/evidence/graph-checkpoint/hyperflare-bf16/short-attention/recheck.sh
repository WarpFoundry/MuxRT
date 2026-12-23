#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for n in 2 4; do
    for set in questions holdout; do
        pair=../fresh-panels-5ea78f6a/$n/$set
        gzip -dc "$pair/pt2.json.gz" >"$tmp/control"
        gzip -dc "$pair/pt2/peer.json.gz" >"$tmp/left"
        gzip -dc "$pair/onnx/peer.json.gz" >"$tmp/right"
        for policy in default short; do
            gzip -dc "runs/$n-$set-$policy.json.gz" >"$tmp/$policy"
        done
        jq -ces --arg n "$n" --arg panel "$set" '
          . as [$orig,$a,$b,$base,$test] |
          if length!=5 or ($base|length)!=384 or ($test|length)!=384 or
             $base!=[$orig.rows[]|{id,token,score}] or
             any([$a,$b][]; .quality_sha!=$orig.quality_sha or
                 [.rows[]|[.id,.answer]]!=[$orig.rows[]|[.id,.answer]]) or
             any(range(384); . as $i| $base[$i].id!=$test[$i].id or
                 ($test[$i].token|type!="number" or floor!=. or .<0) or
                 ($test[$i].score|type!="number" or (isfinite|not) or .>0))
          then error("incomplete or mismatched comparison") else . end |
          [range(384) as $i|$orig.rows[$i] as $x|
           {id:$x.id,base:($x.token==$x.answer),test:($test[$i].token==$x.answer),
            change:($test[$i].token!=$x.token),
            peer:any([$a,$b][];.rows[$i]|.token==.answer or .reverse==.answer)}] |
          {size:$n,$panel,base:map(select(.base))|length,short:map(select(.test))|length,
           changed:map(select(.change))|length,
           lost:map(select(.base and (.test|not))|.id),gained:map(select(.test and (.base|not))|.id),
           peer_losses:map(select(.peer and (.test|not))|.id)}
        ' "$tmp"/{control,left,right,default,short}
    done
done
