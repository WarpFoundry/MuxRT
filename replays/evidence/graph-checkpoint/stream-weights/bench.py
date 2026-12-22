from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
import json,sys
from builders.graph.wire import channel
from replays.benchmarks.graph_baseline import request,panel,digest
host,root,smol,qwen,worker=map(Path,sys.argv[1:])
for name,ck in [('smol',smol),('qwen',qwen)]:
    runs={}
    cases=panel(ck,42)
    for fmt,order in [('onnx',['stock','test']),('pt2',['test','stock'])]:
        src=root/name/fmt
        for label in order:
            binary=root/'control' if label=='stock' else worker
            with TemporaryDirectory(dir=root) as tmp:
                p=Path(tmp)
                (p/'package').mkdir()
                for f in ('deploy.json','package/muxrt_model.json','package/weights.bin'):
                    (p/f).hardlink_to(src/f)
                (p/'package/worker').hardlink_to(binary)
                with channel([host,'stream',p/'deploy.json','--reuse']) as proc:
                    rows=[dict(length=n,**request(proc,True,ids,str(i))) for i,(n,ids) in enumerate(cases)]
                if runs:
                    assert [r['ids'] for r in rows]==[r['ids'] for r in runs['onnx-stock']['rows']]
                runs[fmt+'-'+label]=dict(worker=digest(binary),rows=rows)
                print(name,fmt,label,[[round(median(r[k] for r in rows[6:] if r['length']==n),3) for n in (16,128,512)] for k in ('first_ms','remaining_ms')],flush=True)
    (root/(name+'-runs.json')).write_text(json.dumps(runs))
