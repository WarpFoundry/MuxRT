# Build the isolated matrix sources from the immutable engine revision.
tree=$tmp/src
mx=replays/benchmarks/decoder_panel/mx-tile
mkdir "$tree"
git -C "$root" archive 24e14c95 "$mm" "$mx" src/platform/native/include src/plugins/devices/cuda/native/include \
    src/plugins/llm/execution/native/include |tar -x -C "$tree"
jq --slurpfile plan ../pinned-preload/plan.json '
    .source_sha256=$plan[0].source_sha256 | .execution=($plan[0]|del(.source_sha256))' \
    "$tree/$mm/plugin.json" >"$tmp/plugin.json"
apply_diff(){ gzip -dc "$1.patch.gz"|patch --batch --fuzz=0 -p1 -d "$tree/$mm"; }
apply_diff ../matrix-prefill/trial
cp ../mx-span/mx_span.cuh ../first-mix/norm.cuh ../mixer-stages/partition.cuh "$tree/$mm/"
apply_diff wide
cp grid.cuh "$tree/$mm/"
patch --batch --fuzz=0 -p1 -d "$tree/$mm" <grid.patch
apply_diff product
