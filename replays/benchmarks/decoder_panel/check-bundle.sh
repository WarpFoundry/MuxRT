#!/usr/bin/env bash
# Evaluate one pair of trusted decoder archives against a running local peer.
set -euo pipefail
checkpoint=
trial=false
if [[ ${1:-} == --trial-checkpoint ]]; then
    checkpoint=$(realpath -e "${2:?original model directory}")
    trial=true
    [[ -d "$checkpoint" ]] || exit 2
    shift 2
fi
if [[ $# -lt 12 ]]; then
    echo 'expected [--trial-checkpoint DIR] VERSION DIST PT2 ONNX WEIGHTS PORT PROMPTS QUESTIONS SOURCE SECOND_MODEL NEW_REPORT_DIR ARCHIVE_QUALITY ...' >&2
    exit 2
fi
here=$(dirname "$(realpath -e "$0")")
repo=$(realpath "$here/../../..")
version=$1 dist=$(realpath -e "$2") pt2=$3 onnx=$4 weights=$5 port=$6
prompts=$7 labels=$8 source=$9 second=${10} out=${11}
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
mkdir "$out"
out=$(realpath "$out")
sha256sum -- "${@:12}" >"$out/history.sha256"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
unset MUXRT_MODEL_PLUGINS CUDA_INJECTION64_PATH
export MUXRT_CACHE="$work/cache" XDG_CACHE_HOME="$work/xdg"
"$repo/.github/scripts/smoke-decoder.sh" "$version" "$dist" "$work/install" >"$out/archives.sha256"
root="$work/install/muxrt-$version-linux-x86_64"
host="$root/bin/muxrt"
if [[ -n $checkpoint && ! -f $root/TRIAL.txt ]]; then
    echo "expected a marked trial runtime" >&2
    exit 2
fi
manifest() {
    (cd "$root" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
}
manifest >"$out/installed.sha256"
# Keep the peer identity and verify which local process owns the HTTP socket.
listener() {
    ss -Hlnpt "sport = :$port" | awk '$4 ~ /^127[.]0[.]0[.]1:/ && match($0,/pid=[0-9]+/) {
        print substr($0,RSTART+4,RLENGTH-4); found++ } END{if(found!=1)exit 1}'
}
peer=$(listener)
sha256sum <"/proc/$peer/exe" | sed 's/  -$/  peer/' >"$out/peer.sha256"
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv >"$out/gpu.csv"
# A negative paired verdict has a complete report. Keep checking lifecycle
# and memory in that case. Never turn an incomplete run into a verdict.
status=0
"$here/run-paired.sh" "$host" "$pt2" "$onnx" "$weights" "$port" "$prompts" "$labels" "$source" "$out/paired" "$peer" || status=$?
report="$out/paired/report.json"
# Compute retention even if the joint comparison rejects a score drift.
# Each capture must independently meet the same historical floor.
history_status=0
for graph in pt2 onnx; do
    rc=0
    "$here/archive-quality.sh" "$labels" "$source" "$out/paired/$graph/quality.json" "${@:12}" \
        >"$out/$graph-history.json" || rc=$?
    jq -es --argjson status "$rc" '
        length==1 and (.[0].lost|type=="array") and ($status == (if .[0].lost==[] then 0 else 1 end))
    ' "$out/$graph-history.json" >/dev/null
    if (( rc )); then history_status=1; fi
done
sha256sum -- "${@:12}" | cmp - "$out/history.sha256"
jq -e --argjson status "$status" '
  (.quality_ok|type=="boolean") and (.timing_ok|type=="boolean") and
  ($status == (if .quality_ok and .timing_ok then 0 else 1 end))
' "$report" >/dev/null
test "$(listener)" = "$peer"
cmp "$out/pt2-history.json" "$out/onnx-history.json"
if (( history_status )); then status=1; fi
sha256sum <"/proc/$peer/exe" | sed 's/  -$/  peer/' | cmp - "$out/peer.sha256"
for graph in pt2 onnx; do
    for key in host "$graph/worker"; do
        path=$host
        if [[ $key != host ]]; then path="$root/plugins/gated-blocks/worker"; fi
        digest=$(sha256sum <"$path" | cut -d' ' -f1)
        grep -Fxq "$digest  $key" "$out/paired/sha256.txt"
    done
done
"$repo/extensions/hybrid-cuda/check.sh" "$host" "$pt2" "$prompts" >"$out/resume.log"
bash "$repo/extensions/hybrid-cuda/check-replay.sh" "$host" "$pt2" "$prompts" >"$out/replay.txt"
bash "$here/lifecycle.sh" "$host" "$pt2" "$second" 300 >"$out/lifecycle.json"
if [[ -n $checkpoint ]]; then
    bash "$here/check-direct.sh" --check-grants "$out" "$host" "$checkpoint" "$prompts" "$labels" "$out/paired" >"$out/direct.json"
fi
manifest | cmp - "$out/installed.sha256"
(cd "$dist" && sha256sum -c - <"$out/archives.sha256") >&2
jq -e --argjson trial "$trial" --slurpfile archive "$out/pt2-history.json" --slurpfile life "$out/lifecycle.json" --slurpfile p "$out/paired/pt2/residency.json" \
      --slurpfile o "$out/paired/onnx/residency.json" '
    if $life[0].progress[-1].cycles!=300 or ($life[0].worker_memory|length)!=2
    then error("incomplete lifecycle check") else . end |
    .quality_ok = (.quality_ok and ($archive[0].lost==[])) |
    {timing_ok,quality_ok,peer_score_drift,history:$archive[0],original,quality:.pt2.quality,
     cycles:$life[0].progress[-1].cycles,residency:{pt2:$p[0],onnx:$o[0]},
     passed:(.quality_ok and .timing_ok)} + (if $trial then {trial_checks:["direct","windows","panel-windows","fragments"]} else {} end)
' "$report" >"$out/verdict.json"
cat "$out/verdict.json"
exit "$status"
