from replays.benchmarks import graph_quality as quality, graph_panel
from types import SimpleNamespace
from pathlib import Path
import json,gzip,sys
host,panel,qwen,smol,root = map(Path,sys.argv[1:6])
backend, = sys.argv[6:] or ["eager"]
if backend not in ("eager", "sdpa"):
    raise ValueError("expected eager or sdpa")
suite = "forward-suite" if backend == "sdpa" else "auto-tune-suite"
graph_panel.convert(panel,qwen,smol,root/'converted')
for name,source in [('smol',smol),('qwen',qwen)]:
    ref=Path('replays/evidence/graph-checkpoint/')/suite/name
    labels=json.load(gzip.open(quality.LABELS if name=='qwen' else ref/'labels.json.gz'))
    path=panel if name=='qwen' else root/'converted/panel.json'
    prompts=quality.questions(path,source,None if name=='qwen' else ref/'labels.json.gz')
    assert quality.digest(path)==labels['prefix']
    folder=root/(name+'-body')
    args=SimpleNamespace(host=host,onnx=folder/'onnx',pt2=folder/'pt2',turns=16,cpu_placement='inherit',published_stream=True)
    results={key:quality.run(args,key,prompts,root/'cache')[0] for key in ('onnx','pt2')}
    assert results['onnx']==results['pt2']
    def correct(ids):
        return {i for i,(row,token) in enumerate(zip(labels['rows'],ids,strict=True)) if labels['letters'][row['answer']]==token}
    print(name,'native done',flush=True)
    import torch
    from transformers import AutoModelForCausalLM
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
    model=AutoModelForCausalLM.from_pretrained(source,local_files_only=True,dtype=torch.bfloat16,
                                               attn_implementation=backend).eval().cuda()
    with torch.inference_mode():
        results[backend]=[model(torch.tensor([p],device='cuda'),use_cache=False,logits_to_keep=1)
                          .logits[0,-1].argmax().item() for p in prompts]
    del model
    torch.cuda.empty_cache()
    ours=correct(results['onnx'])
    print(name,'correct',len(ours),backend,len(correct(results[backend])),'different',
          sum(a!=b for a,b in zip(results['onnx'],results[backend])), flush=True)
    for peer in ('vllm','sglang'):
        answers=json.load(gzip.open(ref/(peer+'-answers.json.gz')))['answers']
        theirs=correct(answers[peer])
        print(name,peer,len(ours),len(theirs),'lost',sorted(theirs-ours),'gained',sorted(ours-theirs),'also lost in',backend,sorted((theirs-ours)-correct(results[backend])),flush=True)
    (root/(name+'-quality.json')).write_text(json.dumps(dict(answers=results,panel=labels['prefix'],host=quality.digest(host),manifest=quality.digest(args.onnx/'package/muxrt_model.json'))))
