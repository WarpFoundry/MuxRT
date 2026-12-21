#!/bin/sh
# Build a local preview from trusted release archives on a CUDA machine.
set -eu
usage() {
    echo "usage: $0 VERSION DIST OPTIMIZER CHECKPOINT OUTPUT [--auto-tune SESSION_MIB [--calibrate-with COLLECTOR]]" >&2
    exit 2
}
[ "$#" -ge 5 ] || usage
version=$1
case "$version" in ''|*[!a-zA-Z0-9._-]*) echo "invalid version" >&2; exit 2;; esac
dist=$(realpath -e -- "$2")
optimizer=$(realpath -e -- "$3")
checkpoint=$(realpath -e -- "$4")
smoke=$(realpath -e -- "$(dirname -- "$0")/smoke-decoder-bundle.sh")
if [ -e "$5" ] || [ -L "$5" ]; then
    echo "output already exists" >&2
    exit 2
fi
output=$(realpath -- "$5")
shift 5
case "$#" in
    0) set -- --prefill-rows 512 --stream-turns 16;;
    2|4)
        [ "$1" = --auto-tune ] || usage
        case "$2" in ''|0*|*[!0-9]*) usage;; esac
        budget=$2
        shift 2
        if [ "$#" = 2 ]; then
            [ "$1" = --calibrate-with ] || usage
            collector=$(realpath -e -- "$2")
            test -f "$collector"
            set -- --calibrate-with "$collector"
        fi
        set -- --auto-tune --max-session-mib "$budget" "$@";;
    *) usage;;
esac
work=$(mktemp -d -- "$(dirname -- "$output")/.decoder.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/build"
for kind in runtime builder; do
    archive=muxrt-decoder-$kind-$version-linux-x86_64.tar.gz
    (cd "$dist" && sha256sum -- "$archive" | cmp - "$archive.sha256")
    tar -C "$work/build" -xzf "$dist/$archive"
done
host=$work/build/muxrt-$version-linux-x86_64/bin/muxrt
test "$("$host" --version)" = "MuxRT $version"
(
    cd "$work/build"
    export MUXRT_CACHE="$PWD/cache"
    "$optimizer" decoder-v1 --muxrt "$host" --checkpoint "$checkpoint" \
        --capacity 640 "$@" \
        --bundle-runtime --audit-weights --output decoder
)
mv "$work/build/decoder" "$work/preview"
rm -rf -- "$work/build"
"$smoke" "$work/preview"
mv -nT -- "$work/preview" "$output"
test ! -d "$work/preview"
