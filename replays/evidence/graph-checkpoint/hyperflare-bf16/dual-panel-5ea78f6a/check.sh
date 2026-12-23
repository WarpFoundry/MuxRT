#!/usr/bin/env bash
# Recompute the paired verdicts and historical floor from archived traces.
set -euo pipefail
q=$(realpath -e "${1:?questions.json}")
held=$(realpath -e "${2:?holdout.json}")
cd "$(dirname "$(realpath -e "$0")")"
b=$(realpath ../../../../benchmarks/decoder_panel)
pnl=../../hyperflare-baseline/samples.json
source_file=../greedy/source.json
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
status=0
run=bundle/paired
sha256sum -c --quiet manifests.sha256
digest=$(awk '$2=="./plugins/gated-blocks/worker"{print $1}' bundle/installed.sha256)
grep -Fxq "$digest  ./plugins/hybrid/worker" bundle/installed.sha256
grep -Fxq "$(awk '$2=="./bin/muxrt"{print $1}' bundle/installed.sha256)  host" "$run/sha256.txt"
cmp "$run/weights.json" ../isolated-starts/bundle/paired/weights.json
for kind in pt2 onnx; do
    jq -r --arg k "$kind" '.checkpoints[$k]|to_entries[]|"\(.value)  \($k)/\(.key)"' manifest.json >"$work/input"
    grep -Fxf "$work/input" "$run/sha256.txt" | cmp - "$work/input"
    grep -Fxq "$digest  $kind/worker" "$run/sha256.txt"
    cmp "$run/$kind/peer.identity" ../process-alternation/live/pt2/peer.identity
    head -1 "$run/$kind/peer.identity" | cmp - bundle/peer.sha256
    tail -1 "$run/$kind/peer.identity" | jq -e . | cmp - bundle/peer-capacity.json
    jq -e '.interval_ms==10 and .worker_samples>0 and .peer_samples>0 and
           .worker_mib>0 and .worker_mib<=.peer_mib' "$run/$kind/residency.json" >/dev/null
done
bash "$b/paired-graphs.sh" --report-peer-drift --require-reverse "$pnl" "$q" "$run/pt2" "$run/onnx" "$source_file" >"$work/report" || status=$?
cmp "$run/report.json" "$work/report"
sed 's@  @  ../@' bundle/history.sha256 >"$work/history"
sha256sum --quiet -c "$work/history"
mapfile -t prior < <(cut -c67- "$work/history")
[[ ${#prior[@]} == 95 ]]
for kind in pt2 onnx; do
    bash "$b/archive-quality.sh" "$q" "$source_file" "bundle/paired/$kind/quality.json" "${prior[@]}" >"$work/check"
    cmp "$work/check" "bundle/$kind-history.json"
done
jq -e '.requests==175 and .changed==[] and .scores==[]' bundle/windows.json >/dev/null
jq -e '.requests==1152 and .changed==[]' bundle/panel-windows.json >/dev/null
jq -e '.requests==16 and .changed==[]' bundle/fragments.json >/dev/null
jq -e '.positions_per_order==864 and .orders==["forward","reverse"]' bundle/direct.json >/dev/null
cmp bundle/installed.sha256 bundle/topology/installed.sha256
cmp bundle/topology/inputs.sha256 ../../frozen-decoder/inputs.sha256
cmp bundle/topology/{pt2,onnx}.json
cmp bundle/topology/{pt2,onnx}-windows.json
jq -e '.positions==88 and .matching_prefix==88 and .full_mismatches==[] and
       .incremental_mismatches==[] and .state_mismatches==[]' bundle/topology/comparison.json >/dev/null
jq -es 'length==3 and all(.[]; .scored==true and (.samples|length)==5) and
        (map([.worker_sha256,.samples])|unique|length)==1' bundle/resume-{pt2,onnx,direct}.json >/dev/null
bash "$b/check-holdout.sh" "$pnl" "$q" "$held" held-source.json "$run" bundle/holdout
jq -e --arg sha "$(sha256sum <"$held" | cut -d" " -f1)" --slurpfile primary bundle/direct.json '.questions==$sha and .positions_per_order==864 and .orders==["forward","reverse"] and .worker==$primary[0].worker and .host==$primary[0].host' bundle/holdout/direct.json >/dev/null
jq -e --argjson trial false --argjson direct true --slurpfile archive bundle/pt2-history.json \
  --slurpfile held bundle/holdout/report.json --slurpfile hp bundle/holdout/pt2/residency.json \
  --slurpfile ho bundle/holdout/onnx/residency.json \
  --slurpfile life bundle/lifecycle.json --slurpfile p bundle/paired/pt2/residency.json \
  --slurpfile o bundle/paired/onnx/residency.json --slurpfile local bundle/paired/capacity.json \
  --slurpfile peer bundle/peer-capacity.json -f "$b/bundle-verdict.jq" bundle/paired/report.json >"$work/verdict"
cmp "$work/verdict" bundle/verdict.json
jq -e .passed "$work/verdict"
exit "$status"
