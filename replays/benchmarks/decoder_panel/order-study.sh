#!/usr/bin/env bash
# Diagnostic only. Use the same fresh, independent peer for each arm.
set -euo pipefail
[[ $# == 8 ]] || { echo 'expected HOST DEPLOY_DIR TOKENIZER PORT LAUNCHER PROMPTS QUESTIONS NEW_DIR' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
host=$1 deploy=$2 tokenizer=$3 port=$4 launcher=$5 prompts=$6 questions=$7 out=$8
[[ $port =~ ^[1-9][0-9]{0,4}$ && $port -le 65535 ]] || exit 2
mkdir "$out"
work=$(mktemp -d)
source "$here/peer-session.sh"
trap 'stop_peer; find "$work" -depth -delete' EXIT
go build -o "$work/pair" "$here/loopback.go"
model=$(jq -er .model "$deploy/package/muxrt_model.json")
run() {
    "$work/pair" "$host" "$deploy/deploy.json" "$model" "$port" "$1" "$2" "$tokenizer"
}
graph=direct
i=0
for mode in order order-warm order-warm order; do
    i=$((i+1))
    dir=$out/run$i
    mkdir "$dir"
    start_peer
    cmp "$dir/peer.identity" "$out/run1/peer.identity"
    run "$prompts" timing >"$dir/timing.json"
    run "$questions" "$mode" >"$dir/scores.json"
    stop_peer
done
bash "$here/order-report.sh" "$prompts" "$questions" "$out" >"$out/report.json"
