#!/usr/bin/env bash
set -euo pipefail
profile=${2:-full}
[[ $profile == base || $profile == full ]] || exit 2
q=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=../../../../benchmarks/decoder_panel
panel=../../hyperflare-baseline/samples.json
old=../direct-2b-4b
peer=../rebuilt-cores/2
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
printf "%s  %s\n" 1361a4a96c49f262a391d831e3bb9d875ae83f3955799cae18b0b6a0cfbf8912 "$q" | sha256sum --check --status
cmp "$profile"/{pt2,onnx}/peer.identity
head -1 "$profile"/pt2/peer.identity | cmp - <(head -1 "$peer/peer.identity")
tail -1 "$profile"/pt2/peer.identity | jq -e . | cmp - ../installed-0efcfcf2/bundle/peer-capacity.json
jq -r '.shard_sha256|to_entries[]|"\(.value)  ./weights/\(.key)"' "$profile"/weights.json |
    LC_ALL=C sort -k2 | cmp - <(LC_ALL=C sort -k2 "$peer/weights.sha256")
jq -e '.matched_bytes==3763655360' "$profile"/weights.json >/dev/null
manifest=../installed-0efcfcf2/bundle/installed.sha256
host=$(awk '$2=="./bin/muxrt"{print $1}' "$manifest")
worker=$(awk '$2=="./plugins/gated-blocks/worker"{print $1}' "$manifest")
grep -Fxq "$host  host" "$profile"/sha256.txt
for graph in pt2 onnx; do
    marker="$profile/$graph/base-mib.txt"
    if [[ $profile == base ]]; then
        printf "4112\n" | cmp - "$marker"
    else
        test ! -e "$marker"
    fi
    grep -Fxq "$worker  $graph/worker" "$profile"/sha256.txt
    grep -Fxq "$(jq -r .graph_sha256 "$profile"/weights.json)  $graph/model.safetensors" "$profile"/sha256.txt
done
rc=0
bash "$b/paired-graphs.sh" --report-peer-drift "$panel" "$q" "$profile"/pt2 "$profile"/onnx source.json >"$tmp/report" || rc=$?
cmp "$tmp/report" "$profile"/report.json
jq -e --argjson code "$rc" '($code==0 and .quality_ok and .timing_ok) or
    ($code==1 and ((.quality_ok and .timing_ok)|not))' "$tmp/report" >/dev/null
jq -es -f "$b/validate-sequential.jq" "$old/peer2.json" "$peer/peer2.json" >/dev/null
jq -es --slurpfile quality "$profile"/pt2/quality.json --slurpfile report "$tmp/report" \
    --slurpfile memory1 "$profile"/pt2/residency.json --slurpfile memory2 "$profile"/onnx/residency.json '
    $quality[0] as $live | $report[0] as $r |
    if length!=2 or any(.[]; .quality_sha!=$live.panel_sha256 or .tokenizer!=$live.text_tokenizer_sha256)
    then error("wrong peer panel") end |
    [.[0].rows, .[1].rows, $live.samples] | transpose |
    if any(.[]; (map(.answer)|unique|length)!=1 or (map(.id)|unique|length)!=1)
    then error("misaligned archived answers") end |
    map(select(.[2].local!=.[2].answer and (.[0].token==.[2].answer or
        .[1].token==.[2].answer or .[2].peer==.[2].answer))|.[2].id) as $lost |
    [$memory1[0],$memory2[0]] as $mem |
    if any($mem[]; .interval_ms!=10 or
      ([.worker_samples,.peer_samples,.worker_mib,.peer_mib]|any(.[];type!="number" or .<=0 or floor!=.)))
    then error("missing memory samples") end |
    {peer_losses:$lost, source_losses:$r.original.lost, score_drift:$r.peer_score_drift,
     latency_passed:([$r.pt2.runs[][],$r.onnx.runs[][]|.first_ok,.decode_ok|select(.)]|length),
     memory_ok:all($mem[]; .worker_mib<=.peer_mib)}
    | .passed=($r.quality_ok and $r.timing_ok and .memory_ok and .peer_losses==[])' \
    "$old/peer2.json" "$peer/peer2.json" >"$tmp/verdict"
cmp "$profile/verdict.json" "$tmp/verdict"
jq -e .passed "$tmp/verdict"
