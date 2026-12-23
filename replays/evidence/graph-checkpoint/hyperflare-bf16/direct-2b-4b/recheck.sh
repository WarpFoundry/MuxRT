#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'find "$work" -depth -delete' EXIT
cp ../../../../benchmarks/decoder_panel/loopback.go "$work/"
patch -s -o "$work/solo.go" "$work/loopback.go" <solo.patch
(cd "$work";sha256sum -c "$OLDPWD/client.sha256")
for size in 2 4;do
    jq -se -f solo.jq "local$size.json" "peer$size.json" > "$work/summary.json"
    cmp "$work/summary.json" "summary$size.json"
    jq '{local:.local.forward,peer:.peer.forward,lost,gained,first_passes:([.matches[]|select(.first_ok)]|length),decode_passes:([.matches[]|select(.decode_ok)]|length)}' "$work/summary.json"
done
