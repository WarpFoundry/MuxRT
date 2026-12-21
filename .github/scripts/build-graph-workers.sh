#!/bin/sh
# Only the offline builder carries these optional checkpoint providers.
set -eu
dest=${1:?expected graph builder destination}
extensions/graph-cuda/build.sh "$dest/worker"
for extension in ddpm-cuda sd15-cuda; do
    "extensions/$extension/build.sh" "$dest/providers"
done
