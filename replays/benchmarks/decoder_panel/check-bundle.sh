#!/usr/bin/env bash
# Evaluate one pair of trusted decoder archives against a running local peer.
set -euo pipefail
if [[ $# != 11 ]]; then
    echo 'expected VERSION DIST PT2 ONNX WEIGHTS PORT PROMPTS QUESTIONS SOURCE SECOND_MODEL NEW_REPORT_DIR' >&2
    exit 2
fi
here=$(dirname "$(realpath -e "$0")")
repo=$(realpath "$here/../../..")
version=$1 dist=$(realpath -e "$2") pt2=$3 onnx=$4 weights=$5 port=$6
prompts=$7 labels=$8 source=$9 second=${10} out=${11}
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
mkdir "$out"
out=$(realpath "$out")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
unset MUXRT_MODEL_PLUGINS CUDA_INJECTION64_PATH
export MUXRT_CACHE="$work/cache" XDG_CACHE_HOME="$work/xdg"
"$repo/.github/scripts/smoke-decoder.sh" "$version" "$dist" "$work/install" >"$out/archives.sha256"
root="$work/install/muxrt-$version-linux-x86_64"
host="$root/bin/muxrt"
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
jq -e --argjson status "$status" '
  (.quality_ok|type=="boolean") and (.timing_ok|type=="boolean") and
  ($status == (if .quality_ok and .timing_ok then 0 else 1 end))
' "$report" >/dev/null
test "$(listener)" = "$peer"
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
manifest | cmp - "$out/installed.sha256"
(cd "$dist" && sha256sum -c - <"$out/archives.sha256") >&2
jq -e --slurpfile life "$out/lifecycle.json" --slurpfile p "$out/paired/pt2/residency.json" \
      --slurpfile o "$out/paired/onnx/residency.json" '
    if $life[0].progress[-1].cycles!=300 or ($life[0].worker_memory|length)!=2
    then error("incomplete lifecycle check") else . end |
    {timing_ok,quality_ok,original,quality:.pt2.quality,
     cycles:$life[0].progress[-1].cycles,residency:{pt2:$p[0],onnx:$o[0]},
     passed:(.quality_ok and .timing_ok)}
' "$report" >"$out/verdict.json"
cat "$out/verdict.json"
exit "$status"
