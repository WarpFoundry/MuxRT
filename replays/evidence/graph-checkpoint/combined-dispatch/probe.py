from pathlib import Path
import json, os, subprocess, sys
t,host=map(Path,sys.argv[1:])
for s in ('smol','qwen'):
    plans=json.loads((t/(s+'-result/competition/trials.json')).read_text())['plans']
    profile=json.loads((t/(s+'-profile.json')).read_text())
    shape=next(c for c in profile['projection_choices'] if c['rows']==1 and c['kernel'].startswith('narrow_projection'))
    key=json.dumps(['packed8',1,shape['inputs'],shape['outputs'],False], separators=(',',':'))
    prompt=dict(id='probe',task='forward',model='graph',trace=True,input=dict(token_ids=list(range(128)),max_new_tokens=3))
    env=dict(os.environ,MUXRT_MEASURE_WORKER_STEPS='bindings')
    def run(folder):
        data=subprocess.check_output([host,'run',folder/'deploy.json'],input=json.dumps(prompt)+'\n',text=True,env=env)
        return json.loads(data)
    original=run(t/(s+'-control'))
    for fmt,storage in [('onnx','shared'),('pt2','private')]:
        plan=plans['shared']
        if storage=='private':
            for binding in plan['linear_providers'].values():
                binding.pop('prefill_storage')
                binding.pop('min_rows')
        plan['linear_dispatch']=dict(version=1,multiprocessors=profile['multiprocessors'],choices={key:1})
        path=t/(s+'-'+fmt+'-probe.json')
        path.write_text(json.dumps(plan))
        folder=path.with_suffix('')
        subprocess.run([host,'import','--graph',t/(s+'-base-'+fmt),folder,'--plan',path],check=True,stdout=subprocess.DEVNULL)
        row=run(folder)
        assert row['ok']['token_ids']==original['ok']['token_ids']
        counts=[]
        for step in row['trace']:
            ops=step['resources']['operators']
            counts.append([sum(o.get('projection_kernel')=='cublas' for o in ops),
                           sum(o.get('selection')=='fixed' and o.get('candidate')==1 for o in ops)])
        print(s,fmt,storage,key,counts,flush=True)
        assert counts[0][0]>0 and counts[0][1]==0 and len(counts)==3
        assert all(blas==0 and fixed>0 for blas,fixed in counts[1:])
