#!/usr/bin/env bash
set -euo pipefail
host=$(realpath -e "$1")
checkpoint=$(realpath -e "$2")
panels=$(realpath -e "$3")
n=$4
[[ $n == 2 || $n == 4 ]]
cd "$(dirname "$(realpath -e "$0")")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
bash ../final-scalar-row/score.sh "$host" "$checkpoint" "$panels" >"$work/scores.gz"
cmp "$work/scores.gz" "../paired-ranks/$n.json.gz"
sha256sum <"$work/scores.gz"
