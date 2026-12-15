from reduction_worker import Full
from pathlib import Path
import torch

class Trace(Full):
    def capture(self,folder,rows):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        previous = FlashAttentionImpl.forward
        self.records = []
        def record(obj,layer,query,key,value,kv_cache,attn_metadata,output,*args,**kwargs):
            inputs = [t[:rows].clone() for t in (query,key,value)]
            result = previous(obj,layer,query,key,value,kv_cache,attn_metadata,output,*args,**kwargs)
            self.records.append((inputs+[output[:rows].clone()]))
            return result
        FlashAttentionImpl.forward = record
        self.folder = Path(folder)

    def save(self):
        for i,row in enumerate(self.records):
            for name,item in zip("qkva",row):
                item.float().cpu().numpy().tofile(self.folder/f"{i}-{name}")
        return len(self.records)
