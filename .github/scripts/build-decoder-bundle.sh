#!/bin/sh
# Build a local preview from trusted release archives on a CUDA machine.
set -eu
usage() {
    echo "usage: $0 VERSION DIST OPTIMIZER CHECKPOINT OUTPUT [--auto-tune SESSION_MIB [--event-trials | --calibrate-with COLLECTOR] [--protect-from RECEIPT]]" >&2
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
protected=
collector=
events=
case "$#" in
    0) set -- --prefill-rows 512 --stream-turns 16;;
    2|3|4|5|6)
        [ "$1" = --auto-tune ] || usage
        case "$2" in ''|0*|*[!0-9]*) usage;; esac
        budget=$2
        shift 2
        while [ "$#" -gt 0 ]; do
            case "$1" in
                --event-trials)
                    [ -z "$collector$events" ] || usage
                    events=yes
                    shift
                    continue;;
                --calibrate-with)
                    [ "$#" -ge 2 ] && [ -z "$collector$events" ] || usage
                    collector=$(realpath -e -- "$2")
                    test -f "$collector";;
                --protect-from)
                    [ "$#" -ge 2 ] && [ -z "$protected" ] || usage
                    # The source graph digest omits the chosen physical plan.
                    previous=$(jq -er -s '
                        select(length == 1) | .[0] |
                        if .schema == "graph-decoder-v1" then .artifact
                        elif .schema == "decoder-sources-v1" then
                            {graph_sha256: .tuning.graph_sha256, weights_sha256: .checked.weights_sha256}
                        else empty end |
                        [.graph_sha256, .weights_sha256] |
                        select(all(type == "string" and test("^[a-f0-9]{64}$"))) | join(" ")
                    ' < "$2") || { echo "invalid protected decoder receipt" >&2; exit 2; }
                    protected=${previous% *}
                    weights=${previous#* };;
                *) usage;;
            esac
            shift 2
        done
        if [ -n "$protected" ]; then set -- --protect-graph "$protected"; fi
        if [ -n "$events" ]; then set -- --event-trials "$@"; fi
        if [ -n "$collector" ]; then set -- --calibrate-with "$collector" "$@"; fi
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
if [ -n "$protected" ]; then
    jq -e --arg graph "$protected" --arg weights "$weights" '
        .tuning.protected_graph_sha256 == $graph and .checked.weights_sha256 == $weights
    ' "$work/build/decoder/sources.json" >/dev/null || {
        echo "protected graph or checkpoint weights mismatch" >&2
        exit 1
    }
fi
mv "$work/build/decoder" "$work/preview"
rm -rf -- "$work/build"
"$smoke" "$work/preview"
mv -nT -- "$work/preview" "$output"
test ! -d "$work/preview"
