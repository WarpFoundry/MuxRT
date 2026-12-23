#!/usr/bin/env bash
set -euo pipefail
here=$(dirname "$(realpath -e "$0")")
base=$here/../../evidence/graph-checkpoint
dev=$(realpath -e "${1:?questions.json}")
held=$(realpath -e "${2:?holdout.json}")
source=$(realpath -e "${3:?source report with disjoint_from_sha256}")
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
verify() { bash "$here/check-holdout.sh" "$base/hyperflare-baseline/samples.json" "$@"; }
reject() { if verify "$@" >/dev/null 2>&1; then echo "unexpected success" >&2; exit 1; fi; }
verify "$dev" "$held" "$source"
reject "$held" "$dev" "$source"
for edit in 'del(.disjoint_from_sha256)' '.samples[0].answer+=1' '.samples|=reverse' \
    '.tokenizer="bad"' '.checkpoint_sha256="bad"' '.samples[0].token=null'; do
    jq "$edit" "$source" >"$work/source"
    reject "$dev" "$held" "$work/source"
done
# Also update the declared digest so the overlap itself must cause rejection.
for field in id tokens; do
    jq --arg key "$field" --slurpfile dev "$dev" '.rows[0][$key]=$dev[0].rows[0][$key]' "$held" >"$work/questions"
    jq --arg sha "$(sha256sum <"$work/questions"|cut -d" " -f1)" --slurpfile q "$work/questions" \
        '.panel_sha256=$sha | .samples[0].id=$q[0].rows[0].id' "$source" >"$work/source"
    reject "$dev" "$work/questions" "$work/source"
done
