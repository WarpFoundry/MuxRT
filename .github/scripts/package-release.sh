#!/bin/sh
# Assemble dist/muxrt-VERSION-linux-x86_64.tar.gz and its .sha256 from a release build.
# The binary locates its Python runtime and adapter tools through the src/ tree beside bin/,
# so the archive carries the non-Rust files under src/ (crate sources are left out).
# Usage: .github/scripts/package-release.sh VERSION   (run from the repository root after
#        cargo build --release --locked --bin muxrt)
set -eu
version=${1:?usage: package-release.sh VERSION}
name=muxrt-$version-linux-x86_64
stage=dist/$name
rm -rf "$stage" "dist/$name.tar.gz" "dist/$name.tar.gz.sha256"
mkdir -p "$stage/bin"
install -m 755 target/release/muxrt "$stage/bin/muxrt"
git ls-files -z -- src tests/fixtures/linear requirements \
    LICENSE README.md CHANGELOG.md SECURITY.md CONTRIBUTING.md docs \
  | grep -zv -e '\.rs$' -e '^src/platform/crates/' -e '/Cargo\.toml$' \
  | tar --null -cf - -T - | tar -xf - -C "$stage"
tar -C dist --owner=0 --group=0 --numeric-owner -czf "dist/$name.tar.gz" "$name"
(cd dist && sha256sum "$name.tar.gz" > "$name.tar.gz.sha256")
echo "dist/$name.tar.gz"
