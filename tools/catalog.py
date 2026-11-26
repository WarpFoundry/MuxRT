"""Build a local deployment catalog from actual device headroom and explicit model roots."""
import argparse
import csv
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def devices():
    with open('/proc/meminfo') as f:
        memory=next(int(l.split()[1])//1024 for l in f if l.startswith('MemAvailable:'))
    result={'cpu:0':memory}
    if shutil.which('nvidia-smi'):
        cmd=['nvidia-smi','--query-gpu=uuid,memory.free','--format=csv,noheader,nounits']
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode==0:
            result.update({'cuda:'+uuid.strip():int(mib.strip())
                           for uuid,mib in csv.reader(p.stdout.splitlines())})
    return result

def build(args):
    capacity=devices()
    plans=[]
    for folder in args.models:
        d=folder.resolve()
        dec=(d/'head.pt').is_file()
        base=d
        extra={}
        if (d/'adapter_config.json').is_file():
            name=json.loads((d/'adapter_config.json').read_text())['base_model_name_or_path'].split('/')[-1]
            if args.bases is None: raise ValueError(f'{d.name} needs --bases containing {name}')
            base=(args.bases/name).resolve()
            if not (base/'source-revision').exists():raise ValueError(f'missing verified base {base}')
            extra['adapter']=str(d)
        c=json.loads((base/'config.json').read_text())
        text=c.get('text_config',c)
        if text['model_type']!='qwen3_5_text':raise ValueError('unsupported checkpoint '+str(d))
        big=text['hidden_size']>=5000
        for device in capacity:
            cpu=device.startswith('cpu:')
            # Published capacity budgets are conservative deployment estimates, in MiB.
            # CPU mapped weights can be reclaimed. Bound the resident working set.
            keep= (1536 if cpu else 9000) if big else (1200 if text['hidden_size']<=1024 else 7900)
            reserve={device:keep+512}
            if not cpu:reserve['cpu:0']=768
            p=dict(id=d.name+'@'+device.split(':')[0]+'-'+device.split(':',1)[1],
                   model=d.name,tasks=['classify'] if dec else ['chat','next-token'],plugin='text',
                   compute=[device],resident_mib=reserve,session_mib={device:512 if big else 160},
                   work_mib={device:2048 if big else 700},load_ms=1000,step_ms=500 if cpu else 50,context=args.context,chunk=args.chunk,
                   options=dict(weights=str(base),tokenizer=str(d),library=str(ROOT/'build/edge_native.so'),
                                keep_mib=keep,threads=args.threads,**extra))
            if dec:p['options']['head']=str(d/'head.pt')
            plans.append(p)
    plans.sort(key=lambda p:p['compute'][0].startswith('cpu'))
    return dict(version=1,devices=capacity,plugins={'text':dict(program=args.python,args=[str(ROOT/'plugins/qwen/runner.py')])},plans=plans)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',type=Path,nargs='+')
    p.add_argument('--python',default=sys.executable)
    p.add_argument('--bases',type=Path)
    p.add_argument('--context',type=int,default=512)
    p.add_argument('--chunk',type=int,default=32)
    p.add_argument('--threads',type=int,default=4)
    a=p.parse_args()
    print(json.dumps(build(a),ensure_ascii=False,indent=2))
