#!/bin/sh
# Run a trusted, relocated decoder with no builder or Python on PATH.
set -eu
[ "$#" = 1 ] || { echo "usage: $0 BUNDLE" >&2; exit 2; }
bundle=$(realpath -e "$1")
test -f "$bundle/runtime.json"
test ! -e "$bundle/libexec"
test ! -e "$bundle/exports"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$work"
for pass in cold warm; do
    env -i HOME="$work" PATH="$bundle/bin" MUXRT_CACHE="$work/cache" \
        "$bundle/bin/muxrt" generate "$bundle" "The capital of France is" 12 > "$pass"
done
cmp cold warm
test -s cold
cat cold
