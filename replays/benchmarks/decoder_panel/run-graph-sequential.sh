#!/usr/bin/env bash
# Sequential captures for an explicitly scheduled pair on one GPU.
set -euo pipefail
[[ $# == 5 ]] || { echo "expected HOST PAIR_DIR BUILD_JSON QUESTIONS NEW_DIR" >&2; exit 2; }
host=$(realpath -e "$1")
root=$(realpath -e "$2")
build=$(realpath -e "$3")
questions=$(realpath -e "$4")
out=$(realpath -m "$5")
[[ ! -e $5 && ! -L $5 && -d $(dirname "$out") ]] || exit 2
here=$(dirname "$(realpath -e "$0")")
base=$(realpath "$here/../../evidence/graph-checkpoint")
ref=$base/hyperflare-bf16/direct-2b-4b
work=$(mktemp -d)
stage=
trap 'find "$work" -depth -delete; if [[ -n $stage ]]; then find "$stage" -depth -delete; fi' EXIT
stage=$(mktemp -d "$(dirname "$out")/.pair.XXXXXXXX")
export MUXRT_CACHE=$work/cache CUDA_CACHE_PATH=$work/cuda
cd "$work"
cp "$build" "$stage/build.json"
cp "$questions" questions.json
cp "$base/hyperflare-baseline/samples.json" samples.json
sha256sum --quiet -c "$ref/panels.sha256"
jq -ser -f "$here/graph-schedule.jq" "$stage/build.json" "$root/pt2/config.json" >schedule
jq -r '.checkpoints.pt2|to_entries[]|"\(.value)  \(.key)"' "$stage/build.json" >manifest
for kind in pt2 onnx; do
    (cd "$root/$kind"; sha256sum --quiet -c "$work/manifest")
done
bash "$ref/prepare-client.sh" "$work"
go build -o solo solo.go
for kind in pt2 onnx; do
    "$host" import "$root/$kind" "$work/$kind" --context-tokens 1024 --max-sessions 1 >&2
    plan=$kind/package/muxrt_model.json
    jq -e --slurpfile required schedule '
        .targets.cuda | .context==1024 and .max_sessions==1 and
        (.worker_options | {prefill_tails,rounding})==$required[0]' "$plan" >/dev/null
    sha256sum <"$kind/package/worker" >"$kind.worker"
done
cmp pt2.worker onnx.worker
cp schedule "$stage/options.json"
fingerprint() {
    for f in "$host" solo pt2/package/worker onnx/package/worker; do
        sha256sum <"$f" | cut -d" " -f1
    done
}
fingerprint >before
for kind in pt2 onnx; do
    name=$(jq -er .model "$kind/package/muxrt_model.json")
    ./solo "$host" "$work/$kind/deploy.json" "$name" "$root/$kind/tokenizer.json" \
        "$work/samples.json" "$work/questions.json" >"$stage/$kind.json"
done
fingerprint >after
cmp before after
# Bind each run to the checked build. The manifest remains usable without weights.
jq --arg pt2 "$(sha256sum <"$stage/pt2.json"|cut -d' ' -f1)" \
   --arg onnx "$(sha256sum <"$stage/onnx.json"|cut -d' ' -f1)" \
   '.captures={pt2:$pt2,onnx:$onnx}' "$stage/build.json" >bound.json
mv bound.json "$stage/build.json"
paste -d' ' before <(printf '%s\n' host client pt2-worker onnx-worker) >"$stage/tools.sha256"
for kind in pt2 onnx; do
    (cd "$root/$kind"; sha256sum --quiet -c "$work/manifest")
done
# Retain a complete failing pair for analysis. Never publish a partial capture.
rc=0
bash "$here/check-restarts.sh" "$stage/pt2.json" "$stage/onnx.json" >"$stage/repeat.json" || rc=$?
[[ $rc -le 1 ]] || exit "$rc"
mv -Tn "$stage" "$out"
[[ ! -d $stage ]] || exit 2
stage=
exit "$rc"
