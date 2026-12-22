#!/bin/sh
set -eu
dest=${1:?expected graph builder destination}
extensions/graph-cuda/build.sh "$dest/worker"
