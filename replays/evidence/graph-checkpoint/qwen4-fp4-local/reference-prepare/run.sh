#!/usr/bin/env bash
# Both binaries use the same imported deployment. The release cache starts empty.
set -euo pipefail
[[ $# == 3 ]] || { echo 'expected CONTROL TRIAL DEPLOY.json' >&2; exit 2; }
control=$(realpath -e "$1")
trial=$(realpath -e "$2")
deployment=$(realpath -e "$3")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
export MUXRT_LOCAL_STORAGE=reference
for arm in control1 parallel1 parallel2 control2; do
    export MUXRT_CACHE="$tmp/$arm"
    binary=$control
    if [[ $arm == parallel* ]]; then binary=$trial; fi
    start=$(date +%s%N)
    "$binary" prepare "$deployment" >"$tmp/$arm.out"
    end=$(date +%s%N)
    jq -ce --arg arm "$arm" --argjson ns "$((end-start))" '
        if length!=1 or .[0].before!="local" or .[0].after!="installed"
        then error("expected one fresh installation")
        else .[0] | .plan|=sub("@cuda:GPU-.*$";"@cuda:GPU-0") | .+{$arm,ns:$ns} end
    ' "$tmp/$arm.out"
done
