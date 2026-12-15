#!/usr/bin/env bash
# Reuse the BF16 cuBLAS build tree and original question panels.
set -euo pipefail
: "${OUT:?bf16-gemm replay output}" "${BLAS:?CUDA 13 cuBLAS root}" "${VLLM_PYTHON:?vLLM 0.35.0}"
: "${BF16:?Qwen3-4B}" "${PANELS:?four original panels}"
export BLAS
T=$PWD/replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
here="$Z/bf16-order"
INC=src/plugins/devices/cuda/native/include
export PYTHONPATH="$here:$T${PYTHONPATH:+:$PYTHONPATH}"
unset MUXRT_CPU_PLACEMENT
# Capture with default reduction in a separate directory.
sample="$OUT/default"
OUT="$sample" bash "$Z/default-trace/replay.sh"
mkdir "$sample/deep"
"$VLLM_PYTHON" "$here/deep.py" "$BF16" "$sample/deep"
cmp "$sample/deep/ids.json" "$sample/reference/ids.json"
mkdir "$OUT/gate"
cp -r "$OUT/blas"/{src,extensions,bin} "$OUT/gate/"
git -C "$OUT/gate" apply --unidiff-zero "$here/gate.diff"
cp "$here/order.cuh" "$OUT/gate/extensions/dense-cuda/"
cp "$INC/muxrt/bf16_span.cuh" "$OUT/gate/$INC/muxrt/span.cuh"
"${CUDA_HOME:-/usr/local/cuda}/bin/nvcc" -std=c++17 -O3 -arch=compute_80 -code=compute_80 \
    -shared -Xcompiler=-fPIC -I"$OUT/gate/$INC" -I"$OUT/gate/extensions/dense-cuda" \
    "$here/isolated.cu" -o "$sample/isolated.so"
(cd "$sample" && "$VLLM_PYTHON" "$here/isolated.py" "$BF16" > gate.json)

work="$sample/trace"
mkdir -p "$work" "$sample/actual"
cp -r "$OUT/gate"/{src,extensions,bin} "$work"
python3 - "$work/extensions/dense-cuda/decoder.cuh" "$sample/actual" <<'PY'
import sys,json
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text().replace("        auto project =",'''        auto dump=[&](const char* key,float* src,unsigned cols) {
            auto layer=&b-layers.data();
            size_t bytes=n*cols*sizeof(*src);
            std::vector<char> buffer(bytes);
            check(cudaMemcpy(buffer.data(),src,bytes,cudaMemcpyDeviceToHost));
            std::ofstream('''+json.dumps(sys.argv[2]+"/")+'''+std::to_string(layer)+"-"+key,std::ios::binary)
                .write(buffer.data(),bytes);
        };
        auto project =''').replace('        auto attend =','''        dump("q",q,qd); dump("k",k,kd); dump("v",v,kd);
        auto attend =''').replace('        float* hidden=x;', '''        dump("a",attention,qd);
        float* hidden=x;''')
p.write_text(s)
PY
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
"$work/bin/muxrt" import "$BF16" "$work/deploy" >/dev/null
jq -nc --slurpfile ids "$sample/reference/ids.json" '{id:"one",model:"Qwen3-4B",task:"generate",input:{input_ids:$ids[0],max_new_tokens:1}}' | "$work/bin/muxrt" run "$work/deploy/deploy.json"

python3 "$Z/layer-trace/diag.py" "$sample" actual > "$sample/actual.json"
mkdir "$OUT/joint"
cp -r "$OUT/gate"/{src,extensions,bin} "$OUT/joint/"
git -C "$OUT/joint" apply --unidiff-zero "$here/joint.diff"
for arm in gate joint; do
    work="$OUT/$arm"
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
python3 "$T/phase_bench.py" native "$work/bin/muxrt" "$BF16" "$work/phase.json" --audit-config --repeats 1
python3 "$T/channel_bench.py" native "$work/bin/muxrt" "$BF16" "$PANELS/panel.json" "$work/panel.json" --repeats 0 \
    --extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" \
    --extra-panel "$PANELS/held-prefix.json" --extra-panel "$OUT/fresh-plain.json" --extra-panel "$OUT/fresh-prefix.json"
done
