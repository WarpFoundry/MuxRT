#!/usr/bin/env bash
# Evaluate trusted decoder archives against a local peer.
set -euo pipefail
pair_options=()
peer_args=()
if [[ ${1:-} == --base-only ]]; then pair_options+=(--base-only); shift; fi
fresh=false
if [[ ${1:-} == --fresh-peer ]]; then
    fresh=true
    pair_options+=(--fresh-peer "${2:?local peer launcher}")
    shift 2
fi
checkpoint=
trial=false
install_args=()
if [[ ${1:-} == --trial-checkpoint || ${1:-} == --checkpoint ]]; then
    checkpoint=$(realpath -e "${2:?original model directory}")
    if [[ $1 == --trial-checkpoint ]]; then
        trial=true
        install_args=(--trial)
    fi
    [[ -d "$checkpoint" ]] || exit 2
    shift 2
fi
fixture=
if [[ ${1:-} == --topology ]]; then
    fixture=$(realpath -e "${2:?frozen fixture directory}")
    verifier=$(realpath -e "${3:?SDK verification executable}")
    shift 3
fi
held=
if [[ ${1:-} == --holdout ]]; then
    held=$(realpath -e "${2:?independent panel}")
    held_source=$(realpath -e "${3:?independent source report}")
    shift 3
fi
if [[ -n $checkpoint && $trial == false && -z $held ]]; then
    echo 'standard checkpoint qualification requires --holdout QUESTIONS SOURCE after --topology' >&2
    exit 2
fi
if [[ -n $held && $fresh != true ]]; then
    echo 'use --fresh-peer for independent panel comparisons' >&2
    exit 2
fi
if [[ $# -lt 12 || ( -n $checkpoint && -z $fixture ) ]]; then
    echo 'expected [--base-only] [--fresh-peer LAUNCHER] [--checkpoint DIR | --trial-checkpoint DIR] [--topology FIXTURE VERIFIER (required with checkpoint)] VERSION DIST PT2 ONNX WEIGHTS PORT PROMPTS QUESTIONS SOURCE SECOND_MODEL NEW_REPORT_DIR ARCHIVE_QUALITY ...' >&2
    exit 2
fi
here=$(dirname "$(realpath -e "$0")")
repo=$(realpath "$here/../../..")
version=$1 dist=$(realpath -e "$2") pt2=$3 onnx=$4 weights=$5 port=$6
prompts=$7 labels=$8 source=$9 second=${10} out=${11}
if [[ -n $held ]]; then
    bash "$here/check-holdout.sh" "$prompts" "$labels" "$held" "$held_source"
fi
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
mkdir "$out"
out=$(realpath "$out")
sha256sum -- "${@:12}" >"$out/history.sha256"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
unset MUXRT_MODEL_PLUGINS CUDA_INJECTION64_PATH
export MUXRT_CACHE="$work/cache" XDG_CACHE_HOME="$work/xdg"
"$repo/.github/scripts/smoke-decoder.sh" "${install_args[@]}" "$version" "$dist" "$work/install" >"$out/archives.sha256"
root="$work/install/muxrt-$version-linux-x86_64"
host="$root/bin/muxrt"
manifest() {
    (cd "$root" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
}
manifest >"$out/installed.sha256"
if [[ -n $fixture ]]; then
    bash "$here/verify-topology.sh" --verifier "$verifier" \
        --expected-inputs "$repo/replays/evidence/graph-checkpoint/frozen-decoder/inputs.sha256" \
        "$host" "$fixture" "$out/topology" >&2
    cmp "$out/installed.sha256" "$out/topology/installed.sha256"
fi
# Keep the peer identity and verify which local process owns the HTTP socket.
listener() {
    ss -Hlnpt "sport = :$port" | awk '$4 ~ /^127[.]0[.]0[.]1:/ && match($0,/pid=[0-9]+/) {
        print substr($0,RSTART+4,RLENGTH-4); found++ } END{if(found!=1)exit 1}'
}
if ! "$fresh"; then
    peer=$(listener)
    peer_args+=("$peer")
    jq -eRs -f "$here/capacity.jq" <"/proc/$peer/cmdline" >"$out/peer-capacity.json"
    sha256sum <"/proc/$peer/exe" | sed 's/  -$/  peer/' >"$out/peer.sha256"
fi
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv >"$out/gpu.csv"
# A negative paired verdict has a complete report. Keep checking lifecycle
# and memory in that case. Never turn an incomplete run into a verdict.
status=0
"$here/run-paired.sh" "${pair_options[@]}" "$host" "$pt2" "$onnx" "$weights" "$port" "$prompts" "$labels" "$source" "$out/paired" "${peer_args[@]}" || status=$?
report="$out/paired/report.json"
# Compute retention even if the joint comparison rejects a score drift.
# Each capture must independently meet the same historical floor.
for graph in pt2 onnx; do
    rc=0
    "$here/archive-quality.sh" "$labels" "$source" "$out/paired/$graph/quality.json" "${@:12}" \
        >"$out/$graph-history.json" || rc=$?
    jq -es --argjson status "$rc" '
        length==1 and (.[0].lost|type=="array") and ($status == (if .[0].lost==[] then 0 else 1 end))
    ' "$out/$graph-history.json" >/dev/null
done
sha256sum -- "${@:12}" | cmp - "$out/history.sha256"
jq -e --argjson status "$status" '
  (.quality_ok|type=="boolean") and (.timing_ok|type=="boolean") and
  ($status == (if .quality_ok and .timing_ok then 0 else 1 end))
' "$report" >/dev/null
cmp "$out/pt2-history.json" "$out/onnx-history.json"
held_args=()
if [[ -n $held ]]; then
    held_status=0
    bash "$here/run-paired.sh" "${pair_options[@]}" "$host" "$pt2" "$onnx" "$weights" "$port" \
        "$prompts" "$held" "$held_source" "$out/holdout" || held_status=$?
    [[ $held_status -le 1 ]]
    bash "$here/check-holdout.sh" "$prompts" "$labels" "$held" "$held_source" "$out/paired" "$out/holdout"
    held_args=(--slurpfile held "$out/holdout/report.json"
        --slurpfile hp "$out/holdout/pt2/residency.json" --slurpfile ho "$out/holdout/onnx/residency.json")
fi
if "$fresh"; then
    cmp "$out/paired/"{pt2,onnx}/peer.identity
    head -1 "$out/paired/pt2/peer.identity" >"$out/peer.sha256"
    tail -1 "$out/paired/pt2/peer.identity" | jq -e . >"$out/peer-capacity.json"
else
    test "$(listener)" = "$peer"
    sha256sum <"/proc/$peer/exe" | sed 's/  -$/  peer/' | cmp - "$out/peer.sha256"
fi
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
life_options=()
direct_options=()
if [[ -n $checkpoint && $trial == false ]]; then
    life_options=(--resume)
    direct_options=(--check-resume)
    for graph in pt2 onnx; do
        "$host" import "${!graph}" "$work/$graph" --context-tokens 1024 --max-sessions 1 >&2
        cmp "$root/plugins/gated-blocks/worker" "$work/$graph/package/worker"
        bash "$here/check-resume.sh" "$host" "$work/$graph" --scores >"$out/resume-$graph.json"
    done
fi
bash "$here/lifecycle.sh" "$host" "$pt2" "$second" 300 "${life_options[@]}" >"$out/lifecycle.json"
if [[ -n $checkpoint ]]; then
    bash "$here/check-direct.sh" --check-grants "$out" "${direct_options[@]}" "$host" "$checkpoint" "$prompts" "$labels" "$out/paired" >"$out/direct.json"
    if [[ -n $held ]]; then
        bash "$here/check-direct.sh" "$host" "$checkpoint" "$prompts" "$held" "$out/holdout" >"$out/holdout/direct.json"
    fi
    if [[ $trial == false ]]; then
        jq -es 'length==3 and all(.[]; .scored==true and (.samples|length)==5) and
            (map([.worker_sha256,.samples])|unique|length)==1' \
            "$out"/resume-{pt2,onnx,direct}.json >/dev/null
    fi
fi
bash "$repo/extensions/hybrid-cuda/check-capacity.sh" "$host" "$pt2" "$prompts" >"$out/bound.json"
manifest | cmp - "$out/installed.sha256"
(cd "$dist" && sha256sum -c - <"$out/archives.sha256") >&2
direct=false
if [[ -n $checkpoint ]]; then direct=true; fi
jq -e "${held_args[@]}" --argjson direct "$direct" --argjson trial "$trial" --slurpfile archive "$out/pt2-history.json" --slurpfile life "$out/lifecycle.json" \
      --slurpfile p "$out/paired/pt2/residency.json" --slurpfile o "$out/paired/onnx/residency.json" \
      --slurpfile local "$out/paired/capacity.json" --slurpfile peer "$out/peer-capacity.json" \
      -f "$here/bundle-verdict.jq" "$report" >"$out/verdict.json"
cat "$out/verdict.json"
jq -e '.passed' "$out/verdict.json" >/dev/null
