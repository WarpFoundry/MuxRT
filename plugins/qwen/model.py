"""The in-tree text execution graph. External dependencies are tensor and file primitives."""
import json
from pathlib import Path
import torch
from weights import Weights


class TextGraph:
    def __init__(self, directory, library, device, resident_mib, adapter=None, variant=None):
        torch.ops.load_library(str(Path(library).resolve()))
        config = json.loads((Path(directory)/'config.json').read_text())
        self.config = c = config.get('text_config',config)
        if c['model_type'] != 'qwen3_5_text':
            raise ValueError('unsupported text architecture')
        self.device=device
        self.weights = Weights(directory, device, resident_mib, adapter, variant)
        self.types=c['layer_types']
        if set(self.weights.layers) != set(range(len(self.types))):
            raise ValueError('checkpoint layers do not match the model configuration')
        self.shape=[c[k] for k in ('num_attention_heads','num_key_value_heads','head_dim',
                                  'linear_num_key_heads','linear_num_value_heads',
                                  'linear_key_head_dim','linear_value_head_dim')]
        self.eps=c['rms_norm_eps']
        self.gain=self.weights.get('norm.weight').to(device).float()+1
        rope=c['rope_parameters']
        width=int(self.shape[2]*rope['partial_rotary_factor'])
        self.frequencies=rope['rope_theta']**(-torch.arange(0,width,2,device=device).float()/width)

    @torch.inference_mode()
    def forward(self, ids, state=None):
        offset, old = state if state is not None else (0,[[] for _ in self.types])
        x = self.weights.lookup(ids)
        pos=torch.arange(offset,offset+len(ids),device=self.device)
        angles=torch.outer(pos.float(),self.frequencies).unsqueeze(1)
        cos,sin=angles.cos().to(x.dtype),angles.sin().to(x.dtype)
        updated=[]
        for i,kind in enumerate(self.types):
            weights=self.weights.block(i)
            x, cell=torch.ops.edge_native.block(x,weights,old[i],self.shape,cos,sin,
                                               self.eps,kind=='full_attention')
            updated.append(cell)
        h=x.float()
        norm=(h*torch.rsqrt(h.square().mean(-1,keepdim=True)+self.eps)*self.gain).to(x.dtype)
        return norm,(offset+len(ids),updated)
