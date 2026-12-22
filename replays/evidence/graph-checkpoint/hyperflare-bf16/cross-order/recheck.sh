#!/usr/bin/env bash
set -euo pipefail
questions=$(realpath -e "${1:?questions.json}")
cd "$(dirname "$0")"
bench=../../../../benchmarks/decoder_panel
hash=$(sha256sum <"$questions" | cut -d' ' -f1)
prev=../aligned-service/bundle
cmp capacity.json "$prev/peer-capacity.json"
cmp <(tail -6 graphs.sha256) <(grep -E '/(config.json|model.safetensors|tokenizer.json)$' "$prev/paired/sha256.txt")
cmp <(tail -6 sha256.txt | sed 's|-run/package/|/|') <(grep -E '/(worker|muxrt_model.json|plugin.json)$' "$prev/paired/sha256.txt")
jq -e --arg pt2 "$(awk '$2=="exports/decoder.pt2"{print $1}' graphs.sha256)" --arg hash "$hash" '
    .source_replay.program_sha256==$pt2 and .source_replay.panel_sha256==$hash and
    .source_replay.total==384 and .source_replay.changed==[] and .ready_for_timing==[]' standalone.json
for capture in interleave second; do
    gzip -dc "$capture.json.gz" | jq -es --arg hash "$hash" -f "$bench/cross.jq" "$questions" - | cmp - "$capture.json"
    gzip -dc "$capture.json.gz" | jq -e --slurpfile previous "$prev/paired/pt2/quality.json" '
        ($previous[0].samples | INDEX(.id)) as $old |
        (.samples|length)==1536 and all(.samples[];
          $old[.id|tostring] as $ref | del(.arm,.reverse,.local_first,.peer_logprob)==($ref|del(.peer_logprob)))'
done
mapfile -t files < <(awk '{print "../" $2}' "$prev/history.sha256")
rc=0
report=$(bash "$bench/profile-quality.sh" "$questions" ../graphs/reloaded.json \
    "$prev"/paired/{pt2,onnx}/quality.json "${files[@]}") || rc=$?
test "$rc" = 1
printf '%s\n' "$report" | cmp - profile.json
