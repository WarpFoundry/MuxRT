from replays.benchmarks.graph_baseline import run, panel, digest
import os,sys,json,gzip
from statistics import median
from types import SimpleNamespace
from pathlib import Path
t,host,smol,qwen=map(Path,sys.argv[1:])
for key,source in [('smol',smol),('qwen',qwen)]:
 root=Path('replays/evidence/graph-checkpoint/direct-history-suite')/key
 ref=json.loads(gzip.decompress((root/'vllm-perf.json.gz').read_bytes()))
 cases=panel(source,ref['seed'])
 expected=[s['ids'] for s in ref['runs'][0]['samples']]
 runs=[]
 modes=['default','contraction','wide','narrow','square']
 for fmt in ['onnx','pt2']:
  f=t/(key+'-'+fmt)
  assert digest(f/'package/muxrt_model.json')==ref['identity']['manifest_sha256']
  for mode in (modes if fmt=='onnx' else modes[::-1]):
   os.environ['MUXRT_PROBE_PANELS']=mode
   result=run(SimpleNamespace(host=host,folder=f,capacity=640,published_stream=True,turns=16,cpu_placement='inherit'),'muxrt',cases,t/'cache')
   changed=sum(s['ids']!=ids for s,ids in zip(result['samples'],expected,strict=True))
   runs.append(dict(fmt=fmt,mode=mode,changed=changed,**result))
   print(key,fmt,mode,changed,[round(median(r[field] for r in result['samples'] if r['length']==n),3) for field in ['first_ms','remaining_ms'] for n in [16,128,512]],flush=True)
 (t/(key+'-results.json')).write_text(json.dumps(runs))
