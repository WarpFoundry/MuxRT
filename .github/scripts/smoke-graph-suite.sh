#!/bin/sh
# Exercise trusted matching archives on one CUDA device from the MuxRT source root.
set -eu
light=false
standalone=false
case "${1:-}" in
    --graph-runtime) light=true; shift;;
    --graph-only) light=true; standalone=true; shift;;
esac
case "$#:${6:-}" in
    5:|6:--feedback|7:--strategy) ;;
    *:--pipeline) [ "$#" -ge 7 ] || exit 2;;
    *) echo "usage: $0 [--graph-runtime|--graph-only] VERSION DIST OPTIMIZER EXPORTS DDPM_CHECKPOINT [--feedback | --strategy EXECUTABLE | --pipeline EXECUTABLE ...]" >&2; exit 2;;
esac
mode=${6:-}
strategy=
strategy_sha=
if [ "$mode" = --strategy ]; then
    strategy=$(realpath -e "$7")
    [ -f "$strategy" ] && [ -x "$strategy" ] || exit 2
    strategy_sha=$(sha256sum < "$strategy" | cut -d ' ' -f1)
fi
version=$1
case "$version" in ''|*[!a-zA-Z0-9._-]*) exit 2;; esac
archives=$(realpath -e "$2")
optimizer=$(realpath -e "$3")
[ -f "$optimizer" ] && [ -x "$optimizer" ] || { echo 'expected a trusted optimizer executable' >&2; exit 2; }
identity=$(sha256sum < "$optimizer" | cut -d ' ' -f1)
exports=$(realpath -e "$4")
checkpoint=$(realpath -e "$5")
check=$PWD/replays/benchmarks/native_stock/denoise_installed.py
work=$(mktemp -d)
trap 'rm -r -- "$work"' EXIT
trap 'exit 1' HUP INT TERM
work=$(realpath "$work")
unset MUXRT_MODEL_PLUGINS PYTHONPATH PYTHONOPTIMIZE
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" MUXRT_CACHE="$work/stage" \
    CUDA_CACHE_PATH="$work/cuda" TORCHINDUCTOR_CACHE_DIR="$work/inductor" \
    TRITON_CACHE_DIR="$work/triton" PYTHONDONTWRITEBYTECODE=1
name=muxrt-$version-linux-x86_64
host=$work/$name/bin/muxrt
runtime_file=muxrt-graph-runtime-$version-linux-x86_64.tar.gz
import_file=$name.tar.gz
if "$standalone"; then import_file=$runtime_file; fi
for file in "$import_file" "muxrt-graph-builder-$version-linux-x86_64.tar.gz"; do
    (cd "$archives" && sha256sum "$file") >> "$work/checksums"
    tail -1 "$work/checksums" | cmp - "$archives/$file.sha256"
    tar -xzf "$archives/$file" -C "$work"
done
test "$("$host" --version)" = "MuxRT $version"
runtime=$host
if "$light"; then
    if "$standalone"; then
        test ! -e "$work/$name/plugins"
        test -d "$work/$name/libexec/muxrt-graph/providers"
    else
        (cd "$archives" && sha256sum "$runtime_file") >> "$work/checksums"
        tail -1 "$work/checksums" | cmp - "$archives/$runtime_file.sha256"
    fi
    mkdir "$work/native"
    tar -xzf "$archives/$runtime_file" -C "$work/native"
    runtime=$work/native/$name/bin/muxrt
    test "$("$runtime" --version)" = "MuxRT $version"
    test ! -e "$work/native/$name/plugins"
    test ! -e "$work/native/$name/libexec"
fi
repo=$PWD
shift 5
if [ "$mode" = --pipeline ]; then
    shift
    # Preserve executable paths with whitespace across the working directory change.
    for step do
        absolute=$(realpath -e "$step")
        [ -f "$absolute" ] && [ -x "$absolute" ] || exit 2
        sha256sum < "$absolute" | cut -d ' ' -f1 >> "$work/pipeline"
        shift
        set -- "$@" "$absolute"
    done
    set -- --pipeline "$@"
elif [ -n "$strategy" ]; then
    set -- --propose-with "$strategy" --search-with "$strategy" --select-with "$strategy"
fi
cd "$work"
for fmt in onnx pt2; do
    "$host" import "$checkpoint" "$fmt" --graph "$exports/denoiser.$fmt" >&2
done
python3 -S "$check" "$runtime" onnx pt2 --observations trace.json > base.json
for fmt in onnx pt2; do
    "$optimizer" denoiser-v1 --base "$work/$fmt" --output "$work/joint-$fmt" \
        --muxrt "$host" --graph "$exports/denoiser.$fmt" --checkpoint "$checkpoint" \
        --observations "$work/trace.json" "$@" >&2
done
cmp joint-onnx/denoiser-plan.json joint-pt2/denoiser-plan.json
python3 -S "$check" "$runtime" onnx pt2 joint-onnx joint-pt2 > diffusion.json
if [ -n "$strategy" ]; then
    set -- --strategy "$strategy"
fi
(if "$light"; then set -- --runtime-host "$runtime" "$@"; fi
 cd "$repo" && python3 -S -m replays.benchmarks.graph_release "$host" "$optimizer" \
    "$exports/decoder.onnx" "$exports/decoder.pt2" --diffusion "$work" "$@") > decoder.json
test "$(sha256sum < "$optimizer" | cut -d ' ' -f1)" = "$identity"
if [ -n "$strategy" ]; then
    test "$(sha256sum < "$strategy" | cut -d ' ' -f1)" = "$strategy_sha"
fi
python3 -I -S - "$version" "$identity" "$exports" "$mode" "$strategy_sha" "$runtime" > report.json <<'PY'
from pathlib import Path
import hashlib
import json
import sys

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

archives = {name: value for value, name in map(str.split, Path("checksums").read_text().splitlines())}
diffusion = json.loads(Path("diffusion.json").read_bytes())
if diffusion["rgb_sha256"] != json.loads(Path("base.json").read_bytes())["rgb_sha256"]:
    raise ValueError("base output changed between runs")
diffusion["sources"] = {name: sha(Path(sys.argv[3])/name) for name in ("denoiser.onnx", "denoiser.pt2")}
decoder = json.loads(Path("decoder.json").read_bytes())
if "import_host_sha256" in decoder:
    native = Path(sys.argv[6])
    diffusion.update(host_sha256=sha(native), probe_sha256=sha(native.with_name("muxrt-cuda-probe")))
if decoder["planner_sha256"] != sys.argv[2]:
    raise ValueError("different optimizers for decoder and denoiser")
diffusion["planner_sha256"] = sys.argv[2]
diffusion["plan_sha256"] = sha(Path("joint-onnx/denoiser-plan.json"))
diffusion["manifests"] = {fmt: sha(Path("joint-"+fmt)/"package/muxrt_model.json") for fmt in ("onnx", "pt2")}
if sys.argv[4]:
    diffusion["choices"] = {fmt: json.loads((Path("joint-"+fmt)/"plan-choice.json").read_bytes())
                            for fmt in ("onnx", "pt2")}
else:
    diffusion["canonical_plan_sha256"] = diffusion["plan_sha256"]
report = dict(version=sys.argv[1], archives=archives, optimizer_sha256=sys.argv[2],
              decoder=decoder, diffusion=diffusion)
if sys.argv[4] == "--pipeline":
    steps = Path("pipeline").read_text().splitlines()
    if decoder["pipeline_sha256"] != steps:
        raise ValueError("pipeline changed between workloads")
    report["pipeline_sha256"] = diffusion["pipeline_sha256"] = steps
if sys.argv[5]:
    if decoder["strategy_sha256"] != sys.argv[5]:
        raise ValueError("strategy changed between workloads")
    report["strategy_sha256"] = diffusion["strategy_sha256"] = sys.argv[5]
print(json.dumps(report, indent=2))
PY
if "$light"; then set -- --runtime-archive "$archives/$runtime_file" "$@"; fi
"$optimizer" verify-v1 "$work/report.json" "$@" >&2
cat report.json
