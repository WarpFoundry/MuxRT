#!/usr/bin/env bash
# Retain answer indices for paired scoring without copying prompts or the key.
set -euo pipefail
panel=$1
raw=$2
jq -ce --arg sha "$(sha256sum "$panel"|cut -d' ' -f1)" --slurpfile panel "$panel" '
  $panel[0] as $p | .answers as $ids |
  if .panel_sha256!=$sha or ($ids|length)!=384 then error("panel mismatch") else . end |
  .correct_indices=[$p.rows|to_entries[] | select($ids[.key]==$p.letters[.value.answer]) | .key] |
  if (.correct_indices|length)!=.correct then error("score mismatch") else . end
' "$raw"
