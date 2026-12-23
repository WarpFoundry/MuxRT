#!/usr/bin/env bash
# A failed comparison is a measurement. Malformed input still stops replay.
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
panel=../../hyperflare-baseline/samples.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
measure() {
    local rc=0
    "$@" || rc=$?
    [[ $rc == 0 || $rc == 1 ]] || exit "$rc"
}
for i in 0 0.05 1; do
    gzip -dc "solo-$i.json.gz" >"$work/solo$i"
done
for i in zero1 zero2; do
    gzip -dc "$i.jsonl.gz" | jq -sce 'if length==3 then .[] else error("expected three traces") end' >"$work/data"
    mkdir "$work/$i"
    for j in first repeat quality; do
        read -r line
        printf '%s\n' "$line" >"$work/$i/$j.json"
    done <"$work/data"
done
for i in pt2 onnx; do
    cmp solo-0.identity "graphs/$i/peer.identity"
    ln -s "$PWD/graphs/$i" "$work/$i"
done
measure bash "$b/paired-graphs.sh" --report-peer-drift --require-reverse "$panel" "$q" graphs/pt2 graphs/onnx ../greedy/source.json >"$work/report"
cmp graphs/report.json "$work/report"
sed 's@  @  ../@' ../installed-0efcfcf2/bundle/history.sha256 >"$work/history"
sha256sum --quiet -c "$work/history"
mapfile -t prior < <(cut -c67- "$work/history")
prior+=(../installed-0efcfcf2/bundle/paired/{pt2,onnx}/quality.json)
[[ ${#prior[@]} == 87 ]]
for i in zero1 zero2 pt2 onnx; do
    bash "$b/archive-quality.sh" "$q" ../greedy/source.json "$work/$i/quality.json" "${prior[@]}" >"$work/retained"
    cmp retention.json "$work/retained"
done
for i in zero1 zero2 pt2 onnx; do
    files=("$work/$i"/{first,repeat,quality}.json)
    measure bash "$b/paired.sh" --require-reverse "$panel" "$q" "${files[@]}" >"$work/$i-verdict"
    for side in local peer; do
        jq -se --arg s "$side" '
          . as [$a,$b,$q] | ($s+"_logprob") as $f |
          if any(.[];.clamps_before!=[0,0,0] or .clamps_after!=[0,0,0])
          then error("unexpected clamps") else
          {before:$a.clamps_before,after:$b.clamps_after,
           tokenizer:$a.text_tokenizer_sha256,timing_sha:$a.panel_sha256,quality_sha:$q.panel_sha256,
           first:[$a.samples[]|.[$s]],repeat:[$b.samples[]|.[$s]],
           rows:[$q.samples[]|{id,answer,token:.[$s],score:.[$f],
             reverse:.reverse[$s],reverse_score:.reverse[$f]}]} end
        ' "${files[@]}" >"$work/$i-$side"
    done
done
measure bash "$b/check-restarts.sh" "$work"/{zero1,zero2,pt2,onnx}-local >"$work/local"
measure bash "$b/check-restarts.sh" "$work/solo0" "$work"/{zero1,zero2,pt2,onnx}-peer >"$work/peer"
measure bash "$b/check-restarts.sh" "$work"/solo{0,0.05,1} >"$work/controls"
jq -s '{controls:.[0],zero_budget_peer:.[1],muxrt:.[2],pairs:.[3:]|map(del(.runs))}'     "$work"/{controls,peer,local} "$work"/{zero1,zero2,pt2,onnx}-verdict >"$work/summary"
diff -u summary.json "$work/summary"
