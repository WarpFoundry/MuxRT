#!/usr/bin/env bash
# Run the archived scorer with the current external model and runtime sources.
set -eu
if (( $# < 7 )); then
    echo "usage: $0 MODEL_CHECKOUT PYTHON WEIGHTS SCORE_DIRECTORY FLAT AGENT OUTPUT [--teacher PATH] [--variant PATH]" >&2
    exit 2
fi
engine=$(cd "$(dirname "$0")/../../.." && pwd)
checkout=$(realpath "$1")
interpreter=$2
shift 2
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
mkdir -p "$scratch/tools" "$scratch/plugins" "$scratch/build"
git -C "$engine" show 518638ab18696122e2b0bb36ea0dd27cea52ea2d:tools/fidelity.py > "$scratch/tools/fidelity.py"
ln -s "$checkout/qwen" "$scratch/plugins/qwen"
ln -s "$checkout/build/muxrt_native.so" "$scratch/build/edge_native.so"
# Some historical interpreter launchers replace PYTHONPATH.
"$interpreter" -c 'import runpy, sys
sys.path[:0] = [sys.argv.pop(1), sys.argv.pop(1)]
sys.argv.pop(0)
runpy.run_path(sys.argv[0], run_name="__main__")' "$engine/platform/python" "$engine" "$scratch/tools/fidelity.py" "$@"
