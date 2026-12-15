import sys,random,json
from pathlib import Path
import vllm

if __name__=="__main__":
    model,root = sys.argv[1:]
    rng=random.Random(7236)
    ids=[rng.randrange(1,100000) for _ in range(192)]
    llm=vllm.LLM(model=model,dtype="bfloat16",max_model_len=1024,max_num_seqs=2,
                 enable_prefix_caching=False,kv_cache_memory_bytes=288*2**20,
                 block_size=16,skip_tokenizer_init=True,worker_cls="deeptrace.Trace")
    cfg=vllm.SamplingParams(temperature=0,max_tokens=1,ignore_eos=True,detokenize=False)
    def run():
        return list(llm.generate([{"prompt_token_ids":ids}],cfg,use_tqdm=False)[0].outputs[0].token_ids)
    control=run()
    print(llm.collective_rpc("reduction_profile"))
    llm.collective_rpc("capture",args=(root,len(ids)))
    result=run()
    n=llm.collective_rpc("save")
    print(n,control,result)
    assert result==control and len(n[0])==144
    Path(root,"ids.json").write_text(json.dumps(ids))
