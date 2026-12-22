#!/bin/sh
set -eu
version=${1:?usage: package-graph-builder.sh VERSION [--decoder-only]}
case "$version" in *[!a-zA-Z0-9._-]*) echo 'invalid version' >&2; exit 2;; esac
name=muxrt-$version-linux-x86_64
case "$#:${2:-}" in
    1:) kind=graph;;
    2:--decoder-only) kind=decoder;;
    *) echo 'expected VERSION [--decoder-only]' >&2; exit 2;;
esac
archive=muxrt-$kind-builder-$version-linux-x86_64.tar.gz
mkdir -p dist
work=$(mktemp -d dist/graph.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
dest=$work/$name/libexec/muxrt-graph
mkdir -p "$dest"
if [ "${MUXRT_BUILD_CONTAINER:-}" ]; then
    docker run --rm -v "$PWD:/src:ro" -v "$PWD/$dest:/stage" -w /src \
        "$MUXRT_BUILD_CONTAINER" bash -ec 'apt-get update && apt-get install -y --no-install-recommends nlohmann-json3-dev g++ && .github/scripts/build-graph-workers.sh /stage "$1" && chown -R --reference=/stage /stage/' build "$kind"
else
    .github/scripts/build-graph-workers.sh "$dest" "$kind"
fi
set -- "$name/libexec"
echo "$version" > "$dest/version"
echo graph-target-v1 > "$dest/target-ir-v1"
cp extensions/graph-cuda/operator_abi.h "$dest/"
cp LICENSE "$dest/"
.github/scripts/notices.sh --graph-worker > "$dest/THIRD-PARTY-NOTICES.txt"
.github/scripts/check-native.sh "$work/$name"
tar -C "$work" --sort=name --mtime="@${SOURCE_DATE_EPOCH:-0}" --owner=0 --group=0 --numeric-owner \
    -czf "$work/$archive" "$@"
mv "$work/$archive" dist/
(cd dist && sha256sum "$archive" > "$archive.sha256")
echo "dist/$archive"
