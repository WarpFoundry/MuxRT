from pathlib import Path
from axonmill.compilers import compete_plans as cp, competition, strategies
import json,sys
t,host=map(Path,sys.argv[1:])
for s in ['smol','qwen']:
    profile=json.loads((t/(s+'-profile.json')).read_bytes())
    plan=json.loads((t/(s+'.json')).read_bytes())
    plan.pop('scratch_slots')
    plan.pop('diagnostic_rows')
    def trials(req):
        yield 'native',plan
        candidate=strategies.Request(req.base,plan,1,128)
        for _,alternative in cp.linear_backends(candidate,mode='cublas-prefill-shared',linear_min_rows=128):
            yield 'shared',alternative
    result=cp.compete(host,[t/(s+'-base-'+fmt) for fmt in ['onnx','pt2']],t/(s+'-result'),'auto',
                      competition.measure_installed,128,7,providers=[trials],prefill_rows=512,
                      min_speedup=1.0,require_top_scores=True,direct_stream=profile['direct_stream'],
                      compact_diagnostics=True,dispatch_profile=profile)
    print(s,result,flush=True)
