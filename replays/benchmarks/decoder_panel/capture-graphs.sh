#!/usr/bin/env bash
# Run both installed graph imports. Publish evidence only as a complete pair.
set -euo pipefail
[[ $# == 5 ]] || { echo 'expected HOST PAIRED_DIRECTORY BUILD_REPORT PANEL NEW_OUTPUT' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
host=$(realpath -e "$1")
root=$(realpath -e "$2")
panel=$(realpath -e "$4")
out=$5
[[ ! -e $out && ! -L $out ]] || exit 2
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cp "$3" "$work/build"
cp "$panel" "$work/panel"
jq -er '
    def sha: type=="string" and test("^[0-9a-f]{64}$");
    ["config.json","model.safetensors","tokenizer.json"] as $names |
    if (.exports|keys)!=["decoder.onnx","decoder.pt2"] or
       (all(.exports[];sha)|not) or (.checkpoints|keys)!=["onnx","pt2"] or
       .checkpoints.pt2!=.checkpoints.onnx or (.checkpoints.pt2|keys)!=$names or
       (all(.checkpoints.pt2[];sha)|not)
    then error("invalid or inconsistent paired build")
    else $names[] as $name | "\(.checkpoints.pt2[$name])  \($name)" end' "$work/build" >"$work/manifest"
for kind in pt2 onnx; do
    bash "$here/capture-worker.sh" --cuda "$host" --installed "$root/$kind" \
        "$work/manifest" "$work/panel" "$work/$kind"
done
jq -cen --slurpfile build "$work/build" --slurpfile pt2 "$work/pt2" --slurpfile onnx "$work/onnx" '
    if $pt2!=$onnx then error("graph imports disagree") end |
    {build:$build[0],pt2:$pt2[0],onnx:$onnx[0]}' >"$work/pair"
(set -C; cat "$work/pair" >"$out")
