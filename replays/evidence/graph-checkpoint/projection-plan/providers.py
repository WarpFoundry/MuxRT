"""Compare installation outputs and phase changes using the same archived plans."""
from pathlib import Path
from tempfile import TemporaryDirectory
import gzip,json,subprocess,sys,shutil
from builders.graph.wire import channel
from replays.benchmarks.graph_baseline import panel,request,digest
host,root,smol,qwen,archive=map(Path,sys.argv[1:])
with TemporaryDirectory(dir=root) as tmp:
    install=Path(tmp)/"install"
    shutil.copytree(host.parent.parent,install)
    new=install/'bin/muxrt'
    shutil.copyfile(root/'worker',install/'libexec/muxrt-graph/worker')
    records={}
    for name,ck in [('smol',smol),('qwen',qwen)]:
        plans=json.loads(gzip.decompress((archive/name/'trials.json.gz').read_bytes()))['plans']
        for kind in ('original','combined_graph_bounded_prefill'):
            plan=plans[kind]
            if kind!='original' and name=='qwen':
                assert len({b.get('prefill_storage','copy') for b in plan['linear_providers'].values()})==2
            path=Path(tmp)/'plan.json'
            path.write_text(json.dumps(plan))
            key=name+'/'+kind
            results=records[key]={}
            for fmt in ['onnx','pt2']:
                baseline=None
                for tool in (host,new):
                    with TemporaryDirectory(dir=tmp) as work:
                        dest=Path(work)/"deploy"
                        subprocess.run([tool,'import','--graph',root/name/'exports'/('decoder.'+fmt),dest,'--plan',path],check=True)
                        meta={p:digest(dest/p) for p in ('deploy.json','mapping.json','package/muxrt_model.json','package/weights.bin')}
                        with channel([tool,'stream',dest/'deploy.json','--reuse','--turns','16']) as proc:
                            ids=[request(proc,True,tokens,str(i))['ids'] for i,(_,tokens) in enumerate(panel(ck,42)[:3])]
                        if baseline is not None:
                            assert baseline==(meta,ids)
                            results[fmt]=dict(files=meta,ids=ids)
                        baseline=meta,ids
                print(key,fmt,'verified',flush=True)
            assert results['onnx']['ids']==results['pt2']['ids']
            (root/'providers.json').write_text(json.dumps(records))
