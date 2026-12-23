#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 4 2; do
    gzip -dc "../block-policies/scalar$n.json.gz" >"$work/control"
    refs=("../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json")
    for mixer in matrix input output scalar; do
        for ffn in matrix input output scalar; do
            jq -cse --arg size "$n" --arg mixer "$mixer" --arg ffn "$ffn" '
                .[0] as $run|.[1:] as $refs|
                if length!=4 or ($refs|map([.quality_sha,.tokenizer,[.rows[]|[.id,.answer]]])|unique|length)!=1
                then error("mismatched panels") else . end |
                [range(384) as $i |
                  select(any($refs[];.rows[$i]|.token==.answer or .reverse==.answer))|
                  $refs[0].rows[$i]] as $required|
                if [$run[].id]!=[$required[].id] or any($run[];
                    (.token|type!="number" or .<0 or floor!=.) or (.score|type!="number" or .>0 or (isfinite|not)))
                then error("invalid or incomplete capture") else
                {size:$size,mixer:$mixer,ffn:$ffn,required:($run|length),
                 missed:[range($run|length) as $i|select($run[$i].token!=$required[$i].answer)|$run[$i].id]} end
            ' "results/$n-$mixer-$ffn.json" "$work/control" "${refs[@]}"
        done
    done
done >"$work/grid"
diff -u grid.jsonl "$work/grid"
# These four unsplit schedules must match the published independent worker.
for n in 2 4; do
    for mode in scalar matrix mixer ffn; do
        a=scalar b=scalar
        if [[ $mode == mixer || $mode == matrix ]]; then a=matrix; fi
        if [[ $mode == ffn || $mode == matrix ]]; then b=matrix; fi
        cmp "results/$n-$a-$b.json" "../rounding-pairs/results/$n-$mode-$mode.json"
    done
done
