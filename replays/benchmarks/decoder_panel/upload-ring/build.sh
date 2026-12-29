#!/usr/bin/env bash
# Replay only. Build from a pinned source snapshot outside the checkout.
set -euo pipefail
[[ $# == 2 || $# == 4 ]] || { echo 'expected always|batchOnly NEW_PLUGINS [CHECKPOINT LAYOUT]' >&2;exit 2; }
case "$1" in always|batchOnly) mode=$1;; *) exit 2;; esac
dest=$(realpath -m "$2")
[[ ! -e "$dest/mixed-moe" ]] || { echo 'use a fresh plugin directory' >&2;exit 2; }
if [[ $# == 4 ]];then root=$(realpath -e "$3");layout=$(realpath -e "$4");fi
here=$(dirname "$(realpath -e "$0")")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cd "$here/../../../.."
src=extensions/mixed-moe
device=src/plugins/devices/cuda/native/include
plan=replays/evidence/graph-checkpoint/qwen4-fp4-local/placement-trials/broad-plan.json
git archive ca15345777bb69016c2dba59824ee1c5e7e87003 "$src" "$device" src/platform/native/include \
    src/plugins/llm/execution/native/include "$plan" | tar -x -C "$work"
cd "$work"
cp "$here/muxrt/cuda_upload_ring.cuh" "$device/muxrt/"
gzip -dc "$here/$mode.patch.gz" |patch --batch --forward --fuzz=0 -s -d "$src" -p1
if [[ $# == 4 ]];then
    CPATH="$work/$device${CPATH:+:$CPATH}" bash "$src/check-experts.sh" "$root" "$layout"
fi
bash "$src/build.sh" "$dest" "$plan"
sha256sum "$dest/mixed-moe/worker"
