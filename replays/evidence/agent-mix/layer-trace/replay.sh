#!/usr/bin/env bash
# Run at the repository root with the Qwen3-4B checkpoint and four question panels.
set -euo pipefail
: "${OUT:?empty absolute directory}" "${BIN20:?rc20 CLI}" "${BF16:?Qwen3-4B}"
: "${PANELS:?panel directory}" "${VLLM_PYTHON:?vLLM 0.35.0 interpreter}"
T=replays/benchmarks/native_stock
Z=$PWD/replays/evidence/agent-mix
folder=$Z/column-order
export PYTHONPATH="$PWD/$T${PYTHONPATH:+:$PYTHONPATH}"
unset MUXRT_CPU_PLACEMENT
mkdir -p "$OUT"
work="$OUT/native"
mkdir -p "$work"
git archive 80eb3587 extensions/dense-cuda src/platform/native/include src/plugins/llm/execution/native/include src/plugins/devices/cuda/native/include |tar -x -C "$work"
for patch in occupancy/bf16-kv precision/tile precision/corrected fused-input/fast decode/fast bf16-tile/fast bf16-gate/fast; do
 git -C "$work" apply --unidiff-zero "$Z/$patch.diff"
done
git show 08409a43:extensions/dense-cuda/readout.cuh > "$work/extensions/dense-cuda/readout.cuh"
git show 3bce7805:extensions/dense-cuda/prefill.cuh > "$work/extensions/dense-cuda/prefill.cuh"
git -C "$work" apply --unidiff-zero "$Z/bf16-rounding/rounded.diff"
mkdir -p "$work/bin"
cp "$BIN20" "$work/bin/muxrt"
for patch in align graph; do
    git -C "$work" apply --unidiff-zero "$Z/bf16-output/$patch.diff"
done
panels=(--extra-panel "$PANELS/prefix.json" --extra-panel "$PANELS/held-plain.json" --extra-panel "$PANELS/held-prefix.json")
: "${DATA:?MMLU-Pro test Parquet}"
here="$Z/layer-trace"
export PYTHONPATH="$here:$PYTHONPATH"
python3 - "$DATA" "$BF16" "$OUT" "$Z" <<'PY'
from channel_panel import *
import gzip,sys
data,model,out,z=map(Path,sys.argv[1:])
exclude=set()
for f in ("channel/labels","half/held-labels"):
    panel=json.loads(gzip.decompress((z/(f+".json.gz")).read_bytes()))
    assert panel["data"]==sha256(data.read_bytes()).hexdigest()
    exclude.update(r["id"] for r in panel["rows"])
assert len(exclude)==768
paths=[]
for key in ("plain","prefix"):
    p=out/("fresh-"+key+".json")
    paths.append(p)
    p.write_text(json.dumps(prepare(data,model,Path("extensions/dense-cuda/qk-norm/plugin.json"),key=="prefix",exclude))+"\n")
(out/"fresh-labels.json").write_text(json.dumps(labels(*paths))+"\n")
PY
mkdir "$OUT/reference"
"$VLLM_PYTHON" "$here/sample.py" "$BF16" "$OUT/reference"
for patch in span ordered; do
    git -C "$work" apply --unidiff-zero "$folder/$patch.diff"
done
native="$work"
for dest in candidate alt; do
    if [[ $dest == alt ]]; then
        git -C "$native" apply --unidiff-zero "$here/reciprocal.diff"
    fi
    work="$OUT/trace-$dest"
    mkdir "$work" "$OUT/$dest"
    cp -r "$native"/{src,extensions,bin} "$work/"
    python3 - "$work/extensions/dense-cuda/decoder.cuh" "$OUT/$dest" <<'PY'
from pathlib import Path
import json,sys
p=Path(sys.argv[1])
s=p.read_text().replace('        normalize(x,b.input,normalized,h,n,s.eps);','''        auto dump=[&](const char* key,float* src,unsigned cols) {
            std::vector<float> buffer(n*cols);
            check(cudaMemcpy(buffer.data(),src,n*cols*4,cudaMemcpyDeviceToHost));
            std::ofstream('''+json.dumps(sys.argv[2]+"/")+'''+std::to_string(&b-layers.data())+"-"+key,std::ios::binary)
                .write((const char*)buffer.data(),n*cols*4);
        };
        dump("x",x,h);
        normalize(x,b.input,normalized,h,n,s.eps);
        dump("norm",normalized,h);''').replace('        heads(unsigned(&b-layers.data())','''        dump("rq",q,qd);
        dump("rk",k,kd);
        heads(unsigned(&b-layers.data())''').replace('        auto attend =','''        dump("q",q,qd); dump("k",k,kd); dump("v",v,kd);
        auto attend =''').replace('        // The last layer','''        dump("a",attention,qd);
        // The last layer''')
p.write_text(s)
PY
(cd "$work" && sh extensions/dense-cuda/build.sh "$work/plugins")
"$work/bin/muxrt" import "$BF16" "$work/deploy" >/dev/null
jq -nc --slurpfile ids "$OUT/reference/ids.json" '{id:"one",model:"Qwen3-4B",task:"generate",input:{input_ids:$ids[0],max_new_tokens:1}}' | "$work/bin/muxrt" run "$work/deploy/deploy.json"
    python3 "$here/diag.py" "$OUT" "$dest" > "$OUT/$dest.json"
done
(cd "$native" && sh extensions/dense-cuda/build.sh "$native/plugins")
opts=(--vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16)
select_engine() {
    cmd=(vllm "$VLLM_PYTHON" "${opts[@]}" --vllm-bf16-reduction "$1")
    if [[ $1 == native ]]; then cmd=(native "$native/bin/muxrt"); fi
}
for arm in native full observe; do
    select_engine "$arm"
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" "$PANELS/panel.json" "$OUT/$arm-panel.json" --repeats 0 "${panels[@]}"
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" "$OUT/fresh-plain.json" "$OUT/fresh-$arm.json" --repeats 0 --extra-panel "$OUT/fresh-prefix.json"
done
for arm in native-a full-a full-b native-b observe-a observe-b; do
    select_engine "${arm%-*}"
    python3 "$T/phase_bench.py" "${cmd[@]}" "$BF16" "$OUT/$arm.json" --audit-config --repeats 1
done
