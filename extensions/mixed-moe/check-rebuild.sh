#!/usr/bin/env bash
# A source path, plan and toolchain should identify one worker across builds.
set -euo pipefail
[[ $# == 1 ]] || { echo 'expected PLAN' >&2; exit 2; }
here=$(dirname "$(realpath -e "$0")")
plan=$(realpath -e "$1")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for arm in first second; do
    mkdir -p "$tmp/$arm/tmp"
    TMPDIR="$tmp/$arm/tmp" bash "$here/build.sh" "$tmp/$arm" "$plan"
done
cd "$tmp"
for file in worker plugin.json; do
    cmp "first/mixed-moe/$file" "second/mixed-moe/$file"
    sha256sum {first,second}/mixed-moe/"$file"
done
