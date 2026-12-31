#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C
[[ $# == 2 ]] || { echo "expected BASE_WORKER WAVE_WORKER" >&2; exit 2; }
base=$(realpath -e "$1")
wave=$(realpath -e "$2")
cd "$(dirname "$0")"
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
for arm in base wave;do
    test "$(sha256sum <"${!arm}" | cut -d' ' -f1)" = "$(awk -v p="$arm/package/worker" '$2==p{print $1}' binaries.sha256)"
    awk '$2=="decode"{print $3}' "$arm.tsv"|sort -u >"$tmp/$arm.symbols"
    "${CUOBJDUMP:-cuobjdump}" -sass "${!arm}" |
        awk 'NR==FNR{wanted[$1]=1; next}
             /Function :/{include=($3 in wanted); if(include)seen[$3]++}
             include && /\/\*[0-9a-f]+\*\// {print $0}
             END{for (name in wanted) if(seen[name]!=1) exit 1}' "$tmp/$arm.symbols" - >"$tmp/$arm.code"
    test -s "$tmp/$arm.code"
done
cmp "$tmp/base.symbols" "$tmp/wave.symbols"
cmp "$tmp/base.code" "$tmp/wave.code"
wc -l <"$tmp/base.symbols"
sha256sum <"$tmp/base.code"
