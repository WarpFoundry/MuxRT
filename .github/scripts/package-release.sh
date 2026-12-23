#!/bin/sh
# Build a standalone Linux distribution. A CUDA compiler is needed only here.
set -eu
version=${1:?usage: package-release.sh VERSION [--graph-only|--decoder-only|--decoder-trial]}
case "$version" in *[!a-zA-Z0-9._-]*) echo 'invalid version' >&2; exit 2;; esac
name=muxrt-$version-linux-x86_64
case "$#:${2:-}" in
    1:) archive=$name.tar.gz; features=scheduler,native-chat; mode=full;;
    2:--graph-only) archive=muxrt-graph-runtime-$version-linux-x86_64.tar.gz; features=scheduler; mode=graph;;
    2:--decoder-only) archive=muxrt-decoder-runtime-$version-linux-x86_64.tar.gz; features=scheduler,decoder-chat; mode=decoder;;
    2:--decoder-trial)
        [ -z "${MUXRT_BUILD_CONTAINER:-}" ] || { echo 'trial requires local GPU tests' >&2; exit 2; }
        archive=muxrt-decoder-trial-$version-linux-x86_64.tar.gz
        features=scheduler,decoder-chat
        mode=trial;;
    *) echo 'expected VERSION [--graph-only|--decoder-only|--decoder-trial]' >&2; exit 2;;
esac
mkdir -p dist
work=$(mktemp -d dist/build.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
stage=$work/$name
mkdir -p "$stage/bin"
MUXRT_RELEASE_VERSION="$version" cargo build --release --locked -p muxrt --no-default-features --features "$features" --bin muxrt
install -m 755 "${CARGO_TARGET_DIR:-target}/release/muxrt" "$stage/bin/muxrt"
strip --strip-debug "$stage/bin/muxrt"
if [ "${MUXRT_BUILD_CONTAINER:-}" ]; then
    docker run --rm -v "$PWD:/src:ro" -v "$PWD/$stage:/stage" -w /src \
        "$MUXRT_BUILD_CONTAINER" bash -ec 'mkdir -p /stage/plugins && chown --reference=/stage /stage/plugins && apt-get update && apt-get install -y --no-install-recommends nlohmann-json3-dev g++ && .github/scripts/build-native-plugins.sh /stage/plugins "$1" && chown -R --reference=/stage /stage/plugins /stage/bin/muxrt-cuda-probe' build "$mode"
else
    .github/scripts/build-native-plugins.sh "$stage/plugins" "$mode"
fi
if [ "$mode" = graph ]; then
    rmdir "$stage/plugins"
    cp docs/graph-runtime.md "$stage/README.md"
else
    cp extensions/dense-cuda/default.json "$stage/plugins/"
    cp -R extensions/dense-cuda/recipes "$stage/plugins/"
    if [ "$mode" = trial ]; then
        echo 'SM120 prefill trial. Not for release.' > "$stage/TRIAL.txt"
    fi
    if [ "$mode" = decoder ] || [ "$mode" = trial ]; then
        cp docs/graph-runtime.md "$stage/README.md"
    else
        cp docs/first-chat.md "$stage/README.md"
    fi
fi
cp LICENSE CHANGELOG.md "$stage/"
cp docs/reporting-vulnerabilities.md "$stage/SECURITY.md"
.github/scripts/notices.sh "$features" > "$stage/THIRD-PARTY-NOTICES.txt"
.github/scripts/check-native.sh "$work/$name"
tar -C "$work" --sort=name --mtime="@${SOURCE_DATE_EPOCH:-0}" --owner=0 --group=0 --numeric-owner \
    -czf "$work/$archive" "$name"
mv "$work/$archive" dist/
(cd dist && sha256sum "$archive" > "$archive.sha256")
echo "dist/$archive"
