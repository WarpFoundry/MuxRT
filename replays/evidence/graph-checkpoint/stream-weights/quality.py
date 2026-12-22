"""Check each import in both question orders against the frozen suite."""
import gzip,json,sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from replays.benchmarks import graph_panel,graph_quality
from replays.benchmarks.graph_baseline import digest

host,root,smol,qwen,panel,suite,worker=map(Path,sys.argv[1:])
with TemporaryDirectory(dir=root) as tmp:
    converted=Path(tmp)/"converted"
    graph_panel.convert(panel,qwen,smol,converted)
    for name,ck in [('smol',smol),('qwen',qwen)]:
        questions=graph_quality.questions(converted/'panel.json',ck,converted/'labels.json.gz') if name=='smol' else graph_quality.questions(panel,ck)
        reference=json.loads(gzip.decompress((suite/name/'vllm-answers.json.gz').read_bytes()))
        results={}
        for fmt in ['onnx','pt2']:
            src=root/name/fmt
            with TemporaryDirectory(dir=root) as folder:
                p=Path(folder)
                (p/'package').mkdir()
                for f in ('deploy.json','package/muxrt_model.json','package/weights.bin'):
                    (p/f).hardlink_to(src/f)
                (p/'package/worker').hardlink_to(worker)
                args=SimpleNamespace(host=host,published_stream=True,cpu_placement='inherit',turns=16,**{fmt:p})
                ids,_=graph_quality.run(args,fmt,questions,root/'cache')
                assert len(ids)==384 and ids==reference['answers'][fmt]
                print(name,fmt,len(ids),flush=True)
                results[fmt]=ids
        (root/(name+'-quality.json')).write_text(json.dumps(dict(worker=digest(worker),answers=results)))
