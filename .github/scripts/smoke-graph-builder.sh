#!/bin/sh
set -eu
version=${1:?usage: smoke-graph-builder.sh VERSION [host|--graph-only|--decoder-only]}
root=muxrt-$version-linux-x86_64
addon=muxrt-graph-builder-$version-linux-x86_64.tar.gz
if [ "${2:-}" = --decoder-only ]; then
    addon=muxrt-decoder-builder-$version-linux-x86_64.tar.gz
fi
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
host=$work/$root/bin/muxrt
if [ "${2:-}" = --graph-only ] || [ "${2:-}" = --decoder-only ]; then
    runtime=muxrt-graph-runtime-$version-linux-x86_64.tar.gz
    if [ "${2:-}" = --decoder-only ]; then
        runtime=muxrt-decoder-runtime-$version-linux-x86_64.tar.gz
    fi
    (cd dist && sha256sum -c "$runtime.sha256")
    tar -C "$work" -xzf "dist/$runtime"
    sh src/plugins/devices/cuda/native/tests/probe.sh "$work/$root/bin/muxrt-cuda-probe"
    test "$("$host" --version)" = "MuxRT $version"
    test ! -e "$work/$root/plugins"
    test ! -e "$work/$root/libexec"
    if "$host" chat --help; then exit 1; fi
    "$host" import --help | grep -F 'muxrt import --graph'
elif [ "$#" -eq 2 ]; then
    install -D "$2" "$host"
else
    tar -C "$work" -xzf "dist/$root.tar.gz"
fi
if "$host" import --graph --help 2>"$work/error"; then exit 1; fi
grep -q muxrt-graph-builder "$work/error"
(cd dist && sha256sum -c "$addon.sha256")
tar -C "$work" -xzf "dist/$addon"
"$work/$root/libexec/muxrt-graph/stage-runtime-v1" --help >/dev/null
cd "$work"
if [ "${2:-}" = --decoder-only ]; then
    "$host" generate --help | grep -F 'muxrt generate'
    if "$host" import --help | grep -F 'import CHECKPOINT'; then exit 1; fi
    if "$host" import checkpoint unexpected --graph file.onnx 2>error; then exit 1; fi
    grep -F 'expected muxrt import --graph' error
    test ! -e unexpected
    builder=$root/libexec/muxrt-graph
    test ! -e "$builder/providers"
    if grep -aFq "src/products/muxrt/tools" "$host"; then echo "decoder runtime embeds Python adapter discovery" >&2; exit 1; fi
    test -x "$builder/smoke-decoder-bundle.sh"
    # Check the installed handoff and cleanup on CPU-only release runners.
    cat > optimizer <<'SH'
#!/bin/sh
test "$*" = "decoder-v1 --muxrt $EXPECTED_HOST --checkpoint $EXPECTED_INPUT --capacity 640 --auto-tune --max-session-mib 128 --decode-first --bundle-runtime --audit-weights --output decoder" || exit 1
exit 42
SH
    chmod +x optimizer
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" "$root/bin/muxrt-build-decoder" \
        ./optimizer . preview --auto-tune 128 --decode-first || status=$?
    test "$status" = 42
    test ! -e preview
    test -z "$(find . -maxdepth 1 -name '.decoder.*' -print -quit)"
    cat > optimizer <<'SH'
#!/bin/sh
if [ "$*" = "decoder-v1 --help" ]; then echo "$CAPABILITY"; exit 0; fi
if [ "${EXPECTED_GRAPHS:-}" = single ]; then
    test "$*" = "decoder-v1 --muxrt $EXPECTED_HOST --graph $EXPECTED_INPUT/model.onnx --text-assets $EXPECTED_INPUT --fast-decode --bundle-runtime --output decoder" || exit 1
    exit 42
fi
if [ -n "${EXPECTED_GRAPHS:-}" ]; then
    test "$*" = "decoder-v1 --muxrt $EXPECTED_HOST --graph $EXPECTED_INPUT/model.pt2 --peer-graph $EXPECTED_INPUT/model.onnx --text-assets $EXPECTED_INPUT --fast-decode --bundle-runtime --output decoder" || exit 1
    exit 42
fi
test "$*" = "decoder-v1 --muxrt $EXPECTED_HOST --checkpoint $EXPECTED_INPUT --capacity 640 $OPTIONS --bundle-runtime --audit-weights --output decoder" || exit 1
exit 42
SH
    touch model.pt2 model.onnx
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" CAPABILITY=--fast-decode EXPECTED_GRAPHS=yes \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --from-graphs model.pt2 model.onnx || status=$?
    test "$status" = 42
    test ! -e preview
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" CAPABILITY=--fast-decode EXPECTED_GRAPHS=single \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --from-graph model.onnx || status=$?
    test "$status" = 42
    test ! -e preview
    for capability in --fast-decode legacy; do
        options=--fast-decode
        if [ "$capability" = legacy ]; then options="--prefill-rows 512 --stream-turns 16"; fi
        status=0
        EXPECTED_HOST="$host" EXPECTED_INPUT="$work" CAPABILITY="$capability" OPTIONS="$options" \
            "$root/bin/muxrt-build-decoder" ./optimizer . preview || status=$?
        test "$status" = 42
        test ! -e preview
        test -z "$(find . -maxdepth 1 -name '.decoder.*' -print -quit)"
    done
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" OPTIONS="--attention sdpa --auto-tune --max-session-mib 128" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --attention sdpa --auto-tune 128 || status=$?
    test "$status" = 42
    test ! -e preview
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" OPTIONS="--reserve-session" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --reserve-session || status=$?
    test "$status" = 42
    test ! -e preview
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" \
        OPTIONS="--auto-tune --max-session-mib 128 --reserve-session --linear-provider cublas-prefill-shared --linear-min-rows 128" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --reserve-session \
        --linear-provider cublas-prefill-shared --linear-min-rows 128 || status=$?
    test "$status" = 42
    test ! -e preview
    touch "text inputs.json"
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" OPTIONS="--auto-tune --max-session-mib 128 --check-texts $work/text inputs.json" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --check-texts "text inputs.json" || status=$?
    test "$status" = 42
    test ! -e preview
    touch "strategy input.json"
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" OPTIONS="--auto-tune --max-session-mib 128 --strategy-file $work/strategy input.json" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --strategy-file "strategy input.json" || status=$?
    test "$status" = 42
    test ! -e preview
    graph=$(printf '%064d' 1)
    weights=$(printf '%064d' 2)
    jq -n --arg graph "$graph" --arg weights "$weights" '
        {schema:"decoder-sources-v1",physical_plan_sha256:$graph,
         checked:{weights_sha256:$weights}, files:{"package/weights.bin":$weights}}
    ' > fast.json
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" OPTIONS="--auto-tune --max-session-mib 128 --protect-graph $graph" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --protect-from fast.json || status=$?
    test "$status" = 42
    status=0
    EXPECTED_HOST="$host" EXPECTED_INPUT="$work" \
        OPTIONS="--auto-tune --max-session-mib 128 --protect-graph $graph --strategy-file $work/strategy input.json --reserve-session" \
        "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --reserve-session \
        --strategy-file "strategy input.json" --protect-from fast.json || status=$?
    test "$status" = 42
    test ! -e preview
    jq '.tuning.graph_sha256 = .checked.weights_sha256' fast.json > inconsistent.json
    status=0
    "$root/bin/muxrt-build-decoder" ./optimizer . preview --auto-tune 128 --protect-from inconsistent.json 2>error || status=$?
    test "$status" = 2
    grep -q 'invalid protected decoder receipt' error
    test ! -e preview
    for module in __main__ spatial denoiser denoiser_batch vae; do
        test ! -e "$builder/graph/$module.py"
    done
    # An older full install may have left provider files in place.
    echo 'raise RuntimeError("unexpected provider import")' > "$builder/graph/denoiser_batch.py"
    for schema in denoiser-batch-v1 denoiser-plan-v1; do
        printf '{"schema":"%s"}\n' "$schema" > excluded.json
        if "$host" import --graph --select excluded.json missing --max-session-mib 4 2>error; then exit 1; fi
        grep -q 'unsupported batch policy' error
    done
elif [ "${2:-}" = --graph-only ]; then
    test -f "$root/libexec/muxrt-graph/graph/denoiser_batch.py"
    providers=$root/libexec/muxrt-graph/providers
    for name in ddpm sd15; do
        test -x "$providers/$name/worker"
        jq -e '(.matches | length) > 0 and
               ((has("denoiser") and .denoiser == null) or
                (has("vae") and .vae == null))' "$providers/$name/plugin.json" >/dev/null
    done
    mkdir checkpoint
    jq .matches "$providers/ddpm/plugin.json" >checkpoint/config.json
    if "$host" import checkpoint unexpected 2>error; then exit 1; fi
    grep -q 'requires --graph' error
    test ! -e unexpected
    # An invalid export must fail without using the provider as a static model.
    touch broken.onnx
    if "$host" import checkpoint unexpected --graph broken.onnx 2>error; then exit 1; fi
    grep -q 'checkpoint graph import failed' error
    test ! -e unexpected
fi
echo 'raise RuntimeError("unexpected module search path")' > argparse.py
export PYTHONPATH=$work
"$host" import --graph --help | grep -q -- '--plan'
"$host" import --graph --measure --help | grep -q -- '--matrix-bursts'
if "$host" import --graph --measure --host fake --base out --screen a --holdout b --candidate trial alt 2>error; then exit 1; fi
grep -q 'unrecognized arguments: --host' error
python3 -I - "$PWD/$root/libexec/muxrt-graph" <<'PYTHON'
import sys
sys.path.insert(0, sys.argv[1])
from graph import bindings, libraries, measure, matrix_bursts, device
assert not any(name in sys.modules for name in ("torch", "onnx", "axonmill", "replays"))
PYTHON
"$host" import --graph --route --help | grep -q -- '--max-session-mib'
"$host" import --graph --select --help | grep -q -- '--max-session-mib'
echo '{}' > invalid.json
if "$host" import --graph --select invalid.json out --max-session-mib 4 2>error; then exit 1; fi
grep -q 'unsupported batch policy' error
if "$host" import --graph --route invalid.json a b out --max-session-mib 4 2>error; then exit 1; fi
grep -q 'lengths' error
if "$host" import --graph x.onnx out --worker ./worker 2>error; then exit 1; fi
grep -q 'unrecognized arguments: --worker' error
test ! -e out
python3 -I - <<'PY'
from onnx import TensorProto, helper, save
def value(name):
    return helper.make_tensor_value_info(name, TensorProto.BFLOAT16, [2, 16])
weight = helper.make_tensor("w", TensorProto.BFLOAT16, [16, 16], [1.0]*256)
graph = helper.make_graph([helper.make_node("Gemm", ["x", "w"], ["z"], transB=1),
                           helper.make_node("Relu", ["z"], ["y"])],
                          "smoke", [value("x")], [value("y")], [weight])
save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), "relu.onnx")
PY
"$host" import --graph relu.onnx source.json --inspect-source
"$host" import --graph relu.onnx out
test -f out/deploy.json
cmp "$root/libexec/muxrt-graph/worker" out/package/worker
python3 -I - <<'PY'
import json
from pathlib import Path
mapping = json.loads(Path("out/mapping.json").read_bytes())
plan = {key: mapping[key] for key in ("graph_sha256", "weights_sha256")}
assert json.loads(Path("source.json").read_bytes()) == dict(schema="graph-source-v1", format="onnx", **plan)
assert mapping["projection_layouts"] == dict(version=1, weights={"w0": dict(layout="packed", paired_gate=True)})
plan.update(version=1, axes=["rows"]*3, history=["n2"], fallback=None)
Path("plan.json").write_text(json.dumps(plan))
PY
"$host" import --graph relu.onnx control --plan plan.json
rm relu.onnx out/package/worker
"$host" import --graph out candidate --plan plan.json
diff -r control candidate
if "$host" import --graph candidate nested --plan plan.json 2>error; then exit 1; fi
grep -q 'unplanned BF16' error
printf x >>out/package/weights.bin
if "$host" import --graph out broken --plan plan.json 2>error; then exit 1; fi
grep -q 'mismatch: weights_sha256' error
test ! -e broken
test ! -e nested
