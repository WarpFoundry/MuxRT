#!/usr/bin/env bash
# Run after bf16-order. Use absolute paths and the same single GPU.
set -euo pipefail
: "${OUT:?bf16-order replay directory}" "${BF16:?Qwen3-4B}" "${DATA:?test parquet}"
: "${PANELS:?development panels}" "${VLLM_PYTHON:?vLLM 0.35.0 interpreter}"
Z=$PWD/replays/evidence/agent-mix
T=$PWD/replays/benchmarks/native_stock
export PYTHONPATH="$T${PYTHONPATH:+:$PYTHONPATH}"
unset MUXRT_CPU_PLACEMENT
dest="$OUT/client"
mkdir "$dest"
sha256sum "$OUT/joint/plugins/qk-norm/worker" > "$dest/worker.sha256"
python3 - "$DATA" "$BF16" "$dest" "$Z" <<'PY'
from channel_panel import *
import gzip,sys
data,model,out,z=map(Path,sys.argv[1:])
exclude=set()
for f in ("channel/labels","half/held-labels","layer-trace/fresh-labels"):
    panel=json.loads(gzip.decompress((z/(f+".json.gz")).read_bytes()))
    assert panel["data"]==sha256(data.read_bytes()).hexdigest()
    exclude.update(r["id"] for r in panel["rows"])
assert len(exclude)==1152
paths=[]
for key in ("plain","prefix"):
    p=out/("fresh-"+key+".json")
    paths.append(p)
    p.write_text(json.dumps(prepare(data,model,Path("extensions/dense-cuda/qk-norm/plugin.json"),key=="prefix",exclude))+"\n")
(out/"fresh-labels.json").write_text(json.dumps(labels(*paths))+"\n")
PY
select_engine() {
    if [[ $1 == joint ]]; then
        cmd=(native "$OUT/joint/bin/muxrt")
    else
        cmd=(vllm "$VLLM_PYTHON" --vllm-dtype bfloat16 --vllm-kv-mib 288 --vllm-block-size 16 --vllm-bf16-reduction observe)
    fi
}
for arm in joint observe; do
    select_engine "$arm"
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" "$dest/fresh-plain.json" "$dest/$arm-panel.json" \
        --extra-panel "$dest/fresh-prefix.json" --repeats 0
done
for arm in observe-a joint-a joint-b observe-b; do
    select_engine "${arm%-*}"
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" "$PANELS/panel.json" "$dest/$arm.json" --paired --repeats 1
done
sha256sum -c "$dest/worker.sha256"
python3 "$T/sequence_panel.py" "$BF16" extensions/dense-cuda/qk-norm/plugin.json > "$dest/sequence.json"
for arm in joint observe; do
    select_engine "$arm"
    python3 "$T/channel_bench.py" "${cmd[@]}" "$BF16" "$dest/sequence.json" "$dest/$arm-sequence.json" \
        --sequence --repeats 0
done
