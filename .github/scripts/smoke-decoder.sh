#!/usr/bin/env bash
# Unpack trusted local release artifacts into a new directory. Check the
# runtime before installing its optional builder. Keep the verified copy for
# the GPU tests. Output a sha256sum manifest relative to the archive directory.
set -euo pipefail
kind=runtime
if [[ ${1:-} == --trial ]]; then kind=trial; shift; fi
[[ $# == 3 && $1 =~ ^[a-zA-Z0-9._-]+$ ]] || { echo 'expected [--trial] VERSION DIST NEW_DIRECTORY' >&2; exit 2; }
version=$1
dist=$(realpath -e "$2")
mkdir "$3"
out=$(realpath "$3")
name=muxrt-$version-linux-x86_64
root=$out/$name
repo=$(realpath "$(dirname "$0")/../..")
unset MUXRT_MODEL_PLUGINS
install_archive() {
    local file=muxrt-decoder-$1-$version-linux-x86_64.tar.gz
    (
        cd "$dist"
        sha256sum "$file" | cmp - "$file.sha256"
        tar -xzf "$file" -C "$out" --keep-old-files
        sha256sum "$file"
    )
}
install_archive "$kind"
check_kind() {
    if [[ $kind == trial ]]; then
        [[ -s $root/TRIAL.txt ]] || { echo 'missing trial marker' >&2; exit 2; }
    elif [[ -e $root/TRIAL.txt || -L $root/TRIAL.txt ]]; then
        echo 'trial archive cannot be used as a release runtime' >&2
        exit 2
    fi
}
check_kind
# The official CUDA 13 build must ship both aligned scan variants. Local
# packages built with older toolkits or without cuBLAS can omit them.
if [[ ${MUXRT_REQUIRE_ALIGNED_PREFILL:-0} == 1 ]]; then
    [[ $kind == runtime ]] || exit 2
    cmp "$root/plugins/"{hybrid,gated-blocks}/worker
    symbols=$(nm -C "$root/plugins/hybrid/worker")
    for mode in true false; do
        if ! grep -Fq "hybrid::chunk::run<128, $mode>(" <<<"$symbols"; then
            echo "missing aligned CUDA prefill variant ($mode)" >&2
            exit 2
        fi
    done
    unset symbols
fi
[[ ! -e $root/libexec ]]
sh "$repo/src/plugins/devices/cuda/native/tests/probe.sh" "$root/bin/muxrt-cuda-probe" >&2
for profile in plain qk-norm qk-moe hybrid gated-blocks; do
    test -x "$root/plugins/$profile/worker"
    test -s "$root/plugins/$profile/plugin.json"
done
test "$("$root/bin/muxrt" --version)" = "MuxRT $version"
help=$("$root/bin/muxrt" chat --help)
grep -Fq "muxrt chat MODEL" <<<"$help"
if grep -Eq "muxrt (image|transcribe)|--attach" <<<"$help"; then
    echo "unexpected media command in text package" >&2
    exit 1
fi
"$root/bin/muxrt" --help >&2
install_archive builder
check_kind
test -x "$root/libexec/muxrt-graph/worker"
test "$(cat "$root/libexec/muxrt-graph/version")" = "$version"
"$repo/.github/scripts/check-native.sh" "$root"
