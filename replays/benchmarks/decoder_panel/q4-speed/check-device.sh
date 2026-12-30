#!/usr/bin/env bash
# Exercise the paired analyzer only. No GPU or model is used.
set -euo pipefail
bin=$(realpath -e "${1:?expected path to q4-speed}")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for arm in {0..9}; do
    path=$tmp/$arm
    jq -c --argjson arm "$arm" '
        ($arm/2|floor) as $r | (if ($arm+$r)%2==0 then "muxrt" else "flare" end) as $engine |
        range(9) as $i | (if $i<6 then $i else $i+3*$r end) as $sample |
        (($arm*9+$i)*1000+1) as $start |
        {engine:$engine,round:$r,sample:$sample,warmup:($i<6),prompt:.samples[$sample].prompt,
         begin_ns:$start,end_ns:($start+500),result:{start_mono_ns:$start,
         ids:[range(16)|1],token_logprobs:[range(16)|-1],arrival_ns:[range(16)|20*.+15],
         trace:[{phase:"prefill"},{phase:"prefill"}]}}' ../../../evidence/graph-checkpoint/hyperflare-baseline/samples.json >"$path.jsonl"
    jq -r 'select(.warmup==false) | .result.start_mono_ns as $s |
        ([$s+1,$s+2,1,32,"compute"],
         (range(16) as $i | ($s+20*$i) as $t |
          if .engine=="flare" then [$t+3,$t+4,768,2,"@copy"],[$t+5,$t+7,5376,2,"@copy"]
          else [$t+3,$t+6,993280,2,"@copy"] end)) | @tsv' "$path.jsonl" >"$path.tsv"
    printf '%s\t%s\n' "$path.jsonl" "$path.tsv" >>"$tmp/pairs"
done
"$bin" device-report "$tmp/pairs" | jq -e '
    .rounds==5 and .acceptance=="incomplete" and (.samples|length)==30 and
    (.device_prefill.buckets|length)==3 and
    all(.device_prefill.buckets[]; .muxrt_ns==5 and .flare_ns==6 and .throughput.ratio==1.2)'
reject() {
    if "$bin" device-report "$1" > /dev/null 2>"$tmp/log"; then exit 1; fi
    grep -Fq "$2" "$tmp/log"
}
tac "$tmp/pairs" >"$tmp/reverse"
reject "$tmp/reverse" "overlapping arms"
sed -i "s/\\t993280\\t/\\t4096\\t/g" "$tmp/0.tsv"
reject "$tmp/pairs" "mixed MuxRT readout modes"
sed -i "s/\\t993280\\t/\\t4096\\t/g" "$tmp"/*.tsv
"$bin" device-report "$tmp/pairs" | jq -e '
    .samples|map(select(.engine=="muxrt"))|length==15 and
    all(.[]; .device.output_copy_bytes==4096 and .device.full_score_fallbacks==0)'
# A local comparison must remain separate even when every timing matches.
sed -i 's/"flare"/"local-flare"/g' "$tmp"/*.jsonl
for path in "$tmp"/*.jsonl; do
    jq -c 'if .engine=="local-flare" then .result.top_logprobs=[range(16)|{"token_id:1":-1,"token_id:2":-1,"token_id:3":-2,"token_id:4":-3,"token_id:5":-4}] else . end' "$path" >"$tmp/edit"
    mv "$tmp/edit" "$path"
    if grep -q local-flare "$path"; then
        sed -i "s/\t768\t/\t184\t/g; s/\t5376\t/\t168\t/g" "${path%.jsonl}.tsv"
    fi
done
reject "$tmp/pairs" "panel or order mismatch"
"$bin" local-device-report "$tmp/pairs" | jq -e '
    .reference=="local-flare" and .acceptance=="incomplete" and
    ([.samples[]|select(.engine=="local-flare")]|length)==15'
sed -i "0,/\t184\t/s//\t136\t/" "$tmp/1.tsv"
if "$bin" local-device-report "$tmp/pairs" > /dev/null 2>"$tmp/log"; then exit 1; fi
grep -Fq "missing or ambiguous Flare completion records" "$tmp/log"
sed -i "s/\t136\t/\t184\t/g" "$tmp/1.tsv"
sed -i 's/"local-flare"/"flare"/g' "$tmp"/*.jsonl
sed -i "s/\t184\t/\t768\t/g; s/\t168\t/\t5376\t/g" "$tmp"/*.tsv
sed -i '2d' "$tmp/1.tsv"
reject "$tmp/pairs" "missing or ambiguous Flare completion records"
