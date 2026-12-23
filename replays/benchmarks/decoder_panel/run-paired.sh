#!/usr/bin/env bash
# Run the two exported graph checkpoints against a shared or fresh peer.
set -euo pipefail
budget=()
if [[ ${1:-} == --base-only ]]; then budget=(--base-only); shift; fi
launcher=
if [[ ${1:-} == --fresh-peer ]]; then
    launcher=$(realpath -e "${2:?local peer launcher}")
    [[ -f $launcher && -x $launcher ]] || exit 2
    shift 2
fi
if [[ $# != 9 && ( $# != 10 || -n $launcher ) ]]; then
    echo 'expected [--base-only] [--fresh-peer LAUNCHER] HOST PT2 ONNX WEIGHTS PORT PROMPTS QUESTIONS SOURCE NEW_REPORT_DIR [PEER_PID]' >&2
    exit 2
fi
here=$(dirname "$(realpath -e "$0")")
host=$(realpath -e "$1")
pt2=$(realpath -e "$2")
onnx=$(realpath -e "$3")
weights=$(realpath -e "$4")
port=$5
prompts=$6
questions=$7
source=$8
out=$9
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
mkdir "$out"
work=$(mktemp -d)
source "$here/peer-session.sh"
trap 'stop_peer; find "$work" -depth -delete' EXIT
export MUXRT_CACHE="$work/cache"
go build -o "$work/audit" "$here/weights/main.go"
go build -o "$work/pair" "$here/loopback.go"
for name in config.json model.safetensors tokenizer.json; do
    cmp "$pt2/$name" "$onnx/$name"
done
"$work/audit" "$pt2/model.safetensors" "$weights" >"$out/weights.json"
for graph in pt2 onnx; do
    mkdir "$out/$graph"
    "$host" import "${!graph}" "$work/$graph" --context-tokens 1024 --max-sessions 1 >&2
    if ((${#budget[@]})); then
        bash "$here/base-budget.sh" "$host" "$work/$graph" >"$out/$graph/base-mib.txt"
    fi
done
cmp "$work/pt2/package/worker" "$work/onnx/package/worker"
jq -es 'map(.targets.cuda | {context,max_sessions,resident_mib,session_mib}) |
    if length!=2 or .[0]!=.[1] or .[0].context!=1024 or .[0].max_sessions!=1
    then error("unexpected capacity across graph imports") else .[0] end' \
    "$work"/{pt2,onnx}/package/muxrt_model.json >"$out/capacity.json"
fingerprints() {
    for graph in pt2 onnx; do
        (cd "${!graph}" && sha256sum config.json model.safetensors tokenizer.json) | sed "s@  @  $graph/@"
        (cd "$work/$graph/package" && sha256sum worker muxrt_model.json plugin.json) | sed "s@  @  $graph/@"
    done
    (cd "$work" && sha256sum pair)
    sha256sum <"$host" | sed 's/  -$/  host/'
}
fingerprints >"$out/sha256.txt"
sample_memory() (
    local peer=$1
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits \
        -lms 10 >"$work/gpu" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || :; wait "$monitor" || :' EXIT
    run "$prompts" timing >"$work/resident.json"
    kill "$monitor"
    wait "$monitor" || :
    trap - EXIT
    jq -e --slurpfile first "$dir/first.json" '
        def ids: [.samples[]|[.local.ids,.peer.ids]];
        (ids)==($first[0]|ids) and (.samples|length)==30
    ' "$work/resident.json" >/dev/null
    awk -v peer="$peer" -v cache="$MUXRT_CACHE/" -f "$here/residency.awk" "$work/gpu" >"$dir/residency.json"
)
for graph in pt2 onnx; do
    dir=$out/$graph
    model=$(jq -er .model "$work/$graph/package/muxrt_model.json")
    run() {
        "$work/pair" "$host" "$work/$graph/deploy.json" "$model" "$port" "$1" "$2" "${!graph}/tokenizer.json"
    }
    if [[ -n $launcher ]]; then start_peer; fi
    bash "$here/device.sh" "${budget[@]}" "$host" "${!graph}" "$prompts" >"$dir/device.json"
    run "$prompts" timing >"$dir/first.json"
    run "$questions" quality >"$dir/quality.json"
    run "$prompts" timing >"$dir/repeat.json"
    if [[ -n $launcher ]]; then
        sample_memory "$owned_peer"
        peer_identity "$owned_peer" >"$work/after-peer"
        cmp "$dir/peer.identity" "$work/after-peer"
        stop_peer
    fi
done
# Sample separate runs after all timing trials. Match the full worker cache
# path and the listener PID, never an unrelated process with a similar name.
if [[ $# == 10 ]]; then
    peer=${10}
    [[ $peer =~ ^[1-9][0-9]*$ ]] || exit 2
    for graph in pt2 onnx; do
        dir=$out/$graph
        model=$(jq -er .model "$work/$graph/package/muxrt_model.json")
        sample_memory "$peer"
    done
fi
fingerprints >"$work/after"
cmp "$out/sha256.txt" "$work/after"
bash "$here/paired-graphs.sh" --report-peer-drift --require-reverse "$prompts" "$questions" "$out/pt2" "$out/onnx" "$source" >"$out/report.json"
