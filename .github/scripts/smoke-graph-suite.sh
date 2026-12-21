#!/bin/sh
# Exercise trusted matching archives on one CUDA device from the MuxRT source root.
set -eu
{ [ "$#" = 5 ] || { [ "$#" = 6 ] && [ "$6" = --feedback ]; }; } || { echo "usage: $0 VERSION DIST AXONMILL EXPORTS DDPM_CHECKPOINT [--feedback]" >&2; exit 2; }
feedback=${6:-}
version=$1
case "$version" in ''|*[!a-zA-Z0-9._-]*) exit 2;; esac
archives=$(realpath -e "$2")
axon=$(realpath -e "$3")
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
for file in "$name.tar.gz" "muxrt-graph-builder-$version-linux-x86_64.tar.gz"; do
    (cd "$archives" && sha256sum "$file") >> "$work/checksums"
    tail -1 "$work/checksums" | cmp - "$archives/$file.sha256"
    tar -xzf "$archives/$file" -C "$work"
done
test "$("$host" --version)" = "MuxRT $version"
repo=$PWD
cd "$work"
for fmt in onnx pt2; do
    "$host" import "$checkpoint" "$fmt" --graph "$exports/denoiser.$fmt" >&2
done
python3 -S "$check" "$host" onnx pt2 --observations trace.json > base.json
if [ -n "$feedback" ]; then
    for fmt in onnx pt2; do
        (cd "$axon" && python3 -S -m axonmill.compilers.denoiser_plan "$work/$fmt" "$work/joint-$fmt" \
            --muxrt "$host" --graph "$exports/denoiser.$fmt" --checkpoint "$checkpoint" \
            --channel-views --observations "$work/trace.json" --minimum-bytes 4194304 \
            --proposer axonmill.compilers.strategies:incumbent --search axonmill.compilers.feedback:denoiser) >&2
    done
    cmp joint-onnx/denoiser-plan.json joint-pt2/denoiser-plan.json
    cp joint-onnx/denoiser-plan.json plan.json
else
    (cd "$axon" && python3 -S -m axonmill.compilers.denoiser_plan "$work/onnx" "$work/plan.json" \
        --channel-views --observations "$work/trace.json" --minimum-bytes 4194304) >&2
    for fmt in onnx pt2; do
        "$host" import "$checkpoint" "joint-$fmt" --graph "$exports/denoiser.$fmt" --plan plan.json >&2
    done
fi
python3 -S "$check" "$host" onnx pt2 joint-onnx joint-pt2 > diffusion.json
(cd "$repo" && python3 -S -m replays.benchmarks.graph_release "$host" "$axon/axonmill/compilers/prefix.py" \
    "$exports/decoder.onnx" "$exports/decoder.pt2" --diffusion "$work" ${feedback:+"$feedback"}) > decoder.json
python3 -I -S - "$version" "$axon" "$exports" "$feedback" > report.json <<'PY'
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
diffusion["planner_sha256"] = sha(Path(sys.argv[2])/"axonmill/compilers/denoiser_plan.py")
diffusion["plan_sha256"] = sha(Path("plan.json"))
diffusion["manifests"] = {fmt: sha(Path("joint-"+fmt)/"package/muxrt_model.json") for fmt in ("onnx", "pt2")}
if not sys.argv[4]:
    plan = json.loads(Path("plan.json").read_bytes())
    encoded = (json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
    diffusion["canonical_plan_sha256"] = hashlib.sha256(encoded).hexdigest()
else:
    diffusion["choices"] = {fmt: json.loads((Path("joint-"+fmt)/"plan-choice.json").read_bytes())
                            for fmt in ("onnx", "pt2")}
    diffusion["feedback_sha256"] = sha(Path(sys.argv[2])/"axonmill/compilers/feedback.py")
    diffusion["strategies_sha256"] = sha(Path(sys.argv[2])/"axonmill/compilers/strategies.py")
print(json.dumps(dict(version=sys.argv[1], archives=archives,
                      decoder=json.loads(Path("decoder.json").read_bytes()), diffusion=diffusion), indent=2))
PY
(cd "$axon" && python3 -S -m axonmill.compilers.check_mixed_graphs "$work/report.json" --require-stream ${feedback:+--require-feedback}) >&2
cat report.json
