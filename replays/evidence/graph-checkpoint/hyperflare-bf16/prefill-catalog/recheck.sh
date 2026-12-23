#!/usr/bin/env bash
# Verify both recorded panels. Preserve a rejected engine verdict as exit 1.
set -euo pipefail
dev=$(realpath -e "${1:?questions.json}")
held=$(realpath -e "${2:?holdout.json}")
cd "$(dirname "$(realpath -e "$0")")"
case ${3:-} in 256|1024) cd "$3" ;; *) echo "expected chunk size 256 or 1024" >&2; exit 2 ;; esac
b=../../../../../benchmarks/decoder_panel
timing=../../../hyperflare-baseline/samples.json
prior=../../dual-panel-5ea78f6a
[[ $(wc -l <files.sha256) == 26 ]]
jq -r '.shard_sha256 | to_entries[] | "\(.value)  weights/\(.key)"' questions/weights.json |
    LC_ALL=C sort -k2 | cmp - <(tail -n +2 files.sha256)
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash "$b/check-holdout.sh" "$timing" "$dev" "$held" "$prior/held-source.json" questions holdout
rc=0
bash "$b/paired-graphs.sh" --report-peer-drift --require-reverse "$timing" "$dev" \
    questions/pt2 questions/onnx ../../greedy/source.json >"$tmp/report" || rc=$?
[[ $rc -le 1 && -s $tmp/report ]]
cmp "$tmp/report" questions/report.json
sed 's@  @  ../../@' "$prior/bundle/history.sha256" >"$tmp/history"
sha256sum --quiet -c "$tmp/history"
mapfile -t captures < <(cut -c67- "$tmp/history")
[[ ${#captures[@]} == 95 ]]
for path in pt2 onnx; do
    bash "$b/archive-quality.sh" "$dev" ../../greedy/source.json "questions/$path/quality.json" \
        "${captures[@]}" "$prior"/bundle/paired/{pt2,onnx}/quality.json >"$tmp/$path-history"
    jq -e '.required>=109 and .lost==[]' "$tmp/$path-history" >/dev/null
done
for name in questions holdout; do
    old=paired
    if [[ $name == holdout ]]; then old=holdout; fi
    old=$prior/bundle/$old
    cmp "$old/weights.json" "$name/weights.json"
    cmp "$old/capacity.json" "$name/capacity.json"
    cmp <(grep -v '/worker$' "$old/sha256.txt") <(grep -v '/worker$' "$name/sha256.txt")
    for path in pt2 onnx; do
        head -1 "$name/$path/peer.identity" | cmp - "$prior/bundle/peer.sha256"
        tail -1 "$name/$path/peer.identity" | jq -e . | cmp - "$prior/bundle/peer-capacity.json"
        jq -e '.interval_ms==10 and .worker_samples>0 and .peer_samples>0 and
            .worker_mib>0 and .worker_mib<=.peer_mib' "$name/$path/residency.json" >/dev/null
        grep "  $path/worker$" "$name/sha256.txt" | sed 's/  .*/  -/' | cmp - ../../causal-first-window/worker.sha256
    done
    jq -s -f ../compare.jq "$old"/{pt2,onnx}/quality.json "$name"/{pt2,onnx}/quality.json >"$tmp/$name"
    cmp "$tmp/$name" "$name/comparison.json"
    jq -c '.changed_scores |= length' "$tmp/$name"
    jq -sc -f ../timing.jq "$old/report.json" "$name/report.json" >"$tmp/$name-time"
    cat "$tmp/$name-time"
done
jq -es 'length==6 and all(.[0:2][]; .timing_ok and .quality_ok) and
    all(.[2:4][]; .missed==[] and .new_score_drift==[]) and
    all(.[4:][]; .original_misses==[] and .live_misses==[])' {questions,holdout}/report.json {questions,holdout}/comparison.json "$tmp"/{questions,holdout}-time
