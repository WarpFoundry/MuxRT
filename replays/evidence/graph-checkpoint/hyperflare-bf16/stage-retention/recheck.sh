#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    for role in ranks ref observed; do gzip -dc "$n.$role.gz" >"$work/$role"; done
    gzip -dc "../stage-tails/pt2$n.json.gz" >"$work/current"
    gzip -dc "../block-policies/scalar$n.json.gz" >"$work/control"
    refs=("../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json")
    jq -se --slurpfile ranks "$work/ranks" --slurpfile dots "$work/ref" -f rank.jq \
        "$work/current" "$work/observed" "${refs[@]}" >"$work/report"
    diff -u "$n.json" "$work/report"
    for delta in scalar matrix ffn mixer; do
        for gqa in scalar matrix ffn mixer; do
            [[ $delta != "$gqa" && $delta-$gqa != matrix-scalar && $delta-$gqa != scalar-matrix ]] || continue
            jq -cse --arg size "$n" --arg delta "$delta" --arg gqa "$gqa" '
                .[0] as $run|.[1:] as $refs|
                if length!=4 or ($refs|map([.quality_sha,.tokenizer,[.rows[]|[.id,.answer]]])|unique|length)!=1
                then error("mismatched panels") else . end |
                [range(384) as $i |
                  select(any($refs[];.rows[$i]|.token==.answer or .reverse==.answer))|
                  $refs[0].rows[$i]] as $required|
                if [$run[].id]!=[$required[].id] or any($run[];
                    (.token|type!="number" or .<0 or floor!=.) or (.score|type!="number" or .>0 or (isfinite|not)))
                then error("invalid or incomplete capture") else
                {size:$size,delta:$delta,gqa:$gqa,required:($run|length),
                 missed:[range($run|length) as $i|select($run[$i].token!=$required[$i].answer)|$run[$i].id]} end
            ' "results/$n-$delta-$gqa.json" "$work/control" "${refs[@]}"
        done
    done
done >"$work/grid"
diff -u grid.jsonl "$work/grid"
# The previous six full-panel settings must also have missed a required answer.
jq -se '
    [ .[] | select(.mode=="scalar" or .mode=="matrix" or .mode=="delta" or
                   .mode=="gqa-matrix" or .mode=="ffn" or .mode=="mixer") |
      {size,missed:([.lost[],(.lost_control // .lost_vs_scalar)[]]|unique)} ] as $prior |
    [ .[] | select(has("required")) ] as $new |
    all(["2","4"][]; . as $size |
        [$prior[]|select(.size==$size)] as $previous |
        [$new[]|select(.size==$size)] as $more |
        ($previous|length)==6 and ($more|length)==10 and
        all(($previous[],$more[]);(.missed|length)>0))
' ../block-policies/summary.jsonl ../stage-tails/summary.jsonl grid.jsonl >/dev/null
