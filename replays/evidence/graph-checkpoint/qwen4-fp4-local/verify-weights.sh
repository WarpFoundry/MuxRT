#!/usr/bin/env bash
# Compare the pinned deployment's raw bytes after verifying both manifests.
set -euo pipefail
[[ $# == 4 ]] || { echo 'expected FLARE CHECKPOINT LAYOUT CORE' >&2;exit 2; }
here=$(dirname "$(realpath -e "$0")")
root=$(realpath -e "$here/../../../..")
tmp=$(mktemp -d)
trap 'find "$tmp" -depth -delete' EXIT
bash "$here/verify-input.sh" "$2"
echo "fb5fd7102dbd3c1f089324da81520e4a107db4c0fa37689a12633feb3feb41fb  $3" | sha256sum --check --strict -
bash "$here/verify-deployment.sh" "$1" "$2" "$4" >"$tmp/deployment"
cmp "$here/deployment.json" "$tmp/deployment"
"${CXX:-g++}" -std=c++17 -O2 -Wall -Wextra -Werror -I"$root/src/platform/native/include" \
    "$here/verify-graph-precision.cpp" -l:libzstd.so.1 -o "$tmp/graph-precision"
"$tmp/graph-precision" "$4/model.safetensors" \
    "$4/deployments/gb202-tp1-pool/rank-0/graphs.safetensors" >"$tmp/nodes"
cmp "$here/graph-precision.json" "$tmp/nodes"
"$1" inspect "$4/model.safetensors" --publisher-keys "$2/publisher.json" \
    --deployment gb202-tp1-pool --json --all >"$tmp/report"
bash "$here/verify-table.sh" "$2" "$3" "$4"
for test in lookup routed resident scales;do
    "${CXX:-g++}" -std=c++17 -O3 -Wall -Wextra -Werror \
        -I"$root/src/platform/native/include" -I"$root/extensions/mixed-moe" \
        "$here/verify-$test.cpp" -o "$tmp/$test"
done
"$tmp/lookup" "$2" "$4"
"$tmp/routed" "$2" "$4"
"$tmp/scales" "$2" "$4" "$tmp/report"
"$tmp/resident" "$2" "$3" "$4" "$tmp/report" >"$tmp/matches"
gzip -dc "$here/resident.json.gz" |cmp - "$tmp/matches"
jq '.summary' "$tmp/matches"
jq -e --slurpfile plan "$3" '
    [.matches|to_entries[]|.key as $key|.value[]|select(.encoding=="raw")|
      {a:.allocation,b:.offset,e:(.offset+$plan[0].tensors[$key].bytes)}] |
    sort_by(.a,.b) as $xs |
    length==1212 and all(range(1;length);. as $i|
      $xs[$i].a!=$xs[$i-1].a or $xs[$i].b>=$xs[$i-1].e)
' "$tmp/matches" >/dev/null
echo 'Verified resident matches occupy disjoint raw ranges'
