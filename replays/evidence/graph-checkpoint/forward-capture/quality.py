from replays.benchmarks import graph_quality as quality, graph_panel
from types import SimpleNamespace
from pathlib import Path
import json,gzip,sys
host,panel,qwen,smol,root = map(Path,sys.argv[1:])
graph_panel.convert(panel,qwen,smol,root/'converted')
for name,source in [('smol',smol),('qwen',qwen)]:
    ref=Path('replays/evidence/graph-checkpoint/auto-tune-suite')/name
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
                                               attn_implementation="eager").eval().cuda()
    with torch.inference_mode():
        results['eager']=[model(torch.tensor([p],device='cuda'),use_cache=False,logits_to_keep=1)
                          .logits[0,-1].argmax().item() for p in prompts]
    del model
    torch.cuda.empty_cache()
    ours=correct(results['onnx'])
    print(name,'correct',len(ours),'eager',len(correct(results['eager'])),'different',
          sum(a!=b for a,b in zip(results['onnx'],results['eager'])), flush=True)
    for peer in ('vllm','sglang'):
        answers=json.load(gzip.open(ref/(peer+'-answers.json.gz')))['answers']
        theirs=correct(answers[peer])
        print(name,peer,len(ours),len(theirs),'lost',sorted(theirs-ours),'gained',sorted(ours-theirs),'also lost in eager',sorted((theirs-ours)-correct(results['eager'])),flush=True)
    (root/(name+'-quality.json')).write_text(json.dumps(dict(answers=results,panel=labels['prefix'],host=quality.digest(host),manifest=quality.digest(args.onnx/'package/muxrt_model.json'))))
