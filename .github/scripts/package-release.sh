#!/bin/sh
# Build a standalone Linux distribution. A CUDA compiler is needed only here.
set -eu
version=${1:?usage: package-release.sh VERSION}
case "$version" in *[!a-zA-Z0-9._-]*) echo 'invalid version' >&2; exit 2;; esac
name=muxrt-$version-linux-x86_64
mkdir -p dist
work=$(mktemp -d dist/build.XXXXXXXX)
trap 'rm -rf "$work"' EXIT
stage=$work/$name
mkdir -p "$stage/bin"
MUXRT_RELEASE_VERSION="$version" cargo build --release --locked -p muxrt --features native-chat --bin muxrt
install -m 755 "${CARGO_TARGET_DIR:-target}/release/muxrt" "$stage/bin/muxrt"
strip --strip-debug "$stage/bin/muxrt"
if [ "${MUXRT_BUILD_CONTAINER:-}" ]; then
    docker run --rm -v "$PWD:/src:ro" -v "$PWD/$stage:/stage" -w /src \
        "$MUXRT_BUILD_CONTAINER" bash -ec 'mkdir -p /stage/plugins && chown --reference=/stage /stage/plugins && apt-get update && apt-get install -y --no-install-recommends nlohmann-json3-dev g++ && .github/scripts/build-native-plugins.sh /stage/plugins && chown -R --reference=/stage /stage/plugins'
else
    .github/scripts/build-native-plugins.sh "$stage/plugins"
fi
cp extensions/dense-cuda/default.json "$stage/plugins/"
cp -R extensions/dense-cuda/recipes "$stage/plugins/"
cp LICENSE CHANGELOG.md SECURITY.md "$stage/"
.github/scripts/notices.sh > "$stage/THIRD-PARTY-NOTICES.txt"
cp docs/first-chat.md "$stage/README.md"
tar -C "$work" --sort=name --mtime="@${SOURCE_DATE_EPOCH:-0}" --owner=0 --group=0 --numeric-owner \
    -czf "$work/$name.tar.gz" "$name"
mv "$work/$name.tar.gz" dist/
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "dist/$name.tar.gz"
