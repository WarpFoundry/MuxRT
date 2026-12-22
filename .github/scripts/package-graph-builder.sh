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
mkdir -p "$dest/graph"
if [ "${MUXRT_BUILD_CONTAINER:-}" ]; then
    docker run --rm -v "$PWD:/src:ro" -v "$PWD/$dest:/stage" -w /src \
        "$MUXRT_BUILD_CONTAINER" bash -ec 'apt-get update && apt-get install -y --no-install-recommends nlohmann-json3-dev g++ && .github/scripts/build-graph-workers.sh /stage "$1" && chown -R --reference=/stage /stage/' build "$kind"
else
    .github/scripts/build-graph-workers.sh "$dest" "$kind"
fi
set -- "$name/libexec"
if [ "$kind" = graph ]; then
    # Keep provider matching metadata, never a fallback checkpoint topology.
    for descriptor in "$dest"/providers/*/plugin.json; do
        jq -e 'if has("denoiser") then .denoiser = null
               elif has("vae") then .vae = null
               else error("missing checkpoint graph frontend") end' "$descriptor" > "$descriptor.tmp"
        mv "$descriptor.tmp" "$descriptor"
    done
    cp builders/graph/plugin.py "$dest/graph/__main__.py"
    cp builders/graph/spatial.py builders/graph/vae.py builders/graph/denoiser.py builders/graph/denoiser_batch.py "$dest/graph/"
    cp builders/graph/policies.py "$dest/graph/"
else
    install -D .github/scripts/build-decoder-bundle.sh "$work/$name/bin/muxrt-build-decoder"
    install .github/scripts/smoke-decoder-bundle.sh "$dest/"
    echo "$version" > "$dest/version"
    set -- "$@" "$name/bin/muxrt-build-decoder"
    echo 'EXTRA_POLICIES = {}' > "$dest/graph/policies.py"
fi
install builders/graph/stage_runtime.py "$dest/stage-runtime-v1"
echo graph-target-v1 > "$dest/target-ir-v1"
cp builders/graph/installed.py "$dest/__main__.py"
: > "$dest/graph/__init__.py"
cp builders/graph/onnx_source.py builders/graph/torch_source.py builders/graph/torch_attention.py "$dest/graph/"
cp builders/graph/device.py builders/graph/batch.py builders/graph/group.py builders/graph/routes.py "$dest/graph/"
cp builders/graph/bindings.py builders/graph/libraries.py "$dest/graph/"
cp builders/graph/measure.py builders/graph/widths.py builders/graph/wire.py builders/graph/graph_bursts.py builders/graph/matrix_bursts.py "$dest/graph/"
cp extensions/graph-cuda/operator_abi.h "$dest/"
cp builders/graph/native.py builders/graph/cli.py builders/graph/frontends.py builders/graph/ir.py "$dest/graph/"
cp LICENSE "$dest/"
.github/scripts/notices.sh --graph-worker > "$dest/THIRD-PARTY-NOTICES.txt"
tar -C "$work" --sort=name --mtime="@${SOURCE_DATE_EPOCH:-0}" --owner=0 --group=0 --numeric-owner \
    -czf "$work/$archive" "$@"
mv "$work/$archive" dist/
(cd dist && sha256sum "$archive" > "$archive.sha256")
echo "dist/$archive"
