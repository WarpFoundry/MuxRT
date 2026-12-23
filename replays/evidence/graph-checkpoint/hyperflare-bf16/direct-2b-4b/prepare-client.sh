#!/usr/bin/env bash
# Reconstruct the exact client for archived comparisons, even in source tarballs.
set -euo pipefail
work=$(realpath -e "${1:?client build directory}")
here=$(dirname "$(realpath -e "$0")")
cd "$work"
[[ ! -e loopback.go && ! -L loopback.go && ! -e solo.go && ! -L solo.go ]] || exit 2
gzip -dc "$here/loopback.go.gz" >loopback.go
patch -s --batch --fuzz=0 -o solo.go loopback.go <"$here/solo.patch"
sha256sum -c "$here/client.sha256" >&2
