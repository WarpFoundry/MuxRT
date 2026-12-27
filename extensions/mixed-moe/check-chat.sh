#!/usr/bin/env bash
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected HOST PLUGINS CHECKPOINT' >&2; exit 2; }
export MUXRT_MODEL_PLUGINS="$2" MUXRT_LOCAL_STORAGE=reference
france='What is the capital of France? Answer with just the city name.'
germany='德国的首都是哪里？只回答城市名。'
printf '%s\n' "$france" "$germany" "$france" |
    "$1" chat "$3" - 16 | diff -u <(printf 'Paris\n柏林\nParis\n') -
