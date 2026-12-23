#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
for n in 2 4; do
    gzip -dc "../block-policies/scalar$n.json.gz" >"$work/control"
    refs=("../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json")
    for delta in scalar matrix ffn mixer; do
        for gqa in scalar matrix ffn mixer; do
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
b=../../../../benchmarks/decoder_panel
for n in 2; do
    dir=pair$n
    gzip -dc "../block-policies/scalar$n.json.gz" >"$work/control"
    jq -e --slurpfile options "$dir/options.json" '
        .checkpoints.pt2==.checkpoints.onnx and
        .execution=={prefill_tail:"matrix",rounding:"graph"} and
        ($options[0]|.rounding=="graph" and (.prefill_tails|length)>0 and all(.prefill_tails[];.=="matrix"))
    ' "$dir/build.json" >/dev/null
    for kind in pt2 onnx; do
        gzip -dc "$dir/$kind.json.gz" >"$work/$kind"
        test "$(sha256sum <"$work/$kind"|cut -d' ' -f1)" = "$(jq -r --arg k "$kind" '.captures[$k]' "$dir/build.json")"
        jq -se '.[0].rows as $answers |
            [.[1][].id] as $ids | [$answers[]|select(.id as $id | $ids|index($id))|
            {id,token,score}]==.[1]' "$work/$kind" "results/$n-matrix-matrix.json" >/dev/null
        for peer in "../direct-2b-4b/peer$n.json" "../rebuilt-cores/$n/peer$n.json" "$work/control"; do
            jq -se -f ../direct-2b-4b/solo.jq "$work/$kind" "$peer"
        done | jq -cs --arg kind "$kind" '
           if length!=3 then error("missing reference") else
           {frontend:$kind,correct:.[0].local.forward,lost_control:.[2].lost,
            lost_union:([.[0:2][].lost[]]|unique),timings:.[1].local.timings,
            slower:[.[1].matches[]|select(.first_ok==false or .decode_ok==false)]} end'
    done >"$work/pair"
    diff -u "$dir/summary.jsonl" "$work/pair"
    bash "$b/check-restarts.sh" "$work/pt2" "$work/onnx" >"$work/repeat"
    diff -u "$dir/repeat.json" "$work/repeat"
done
