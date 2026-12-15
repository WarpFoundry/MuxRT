import torch
import vllm
from vllm import _custom_ops as ops
import json

torch.manual_seed(74832)
torch.set_default_device("cuda")
bf = torch.bfloat16
def rnd(*sizes):
    return torch.randn(*sizes).to(bf)

result = {"vllm":vllm.__version__, "device":torch.cuda.get_device_name()}
def compare(name, out, **variants):
    result[name] = dict(elements=out.numel(), **{k:int((out!=v.to(bf)).sum()) for k,v in variants.items()})

for h in (128,2560):
    x,r,w = rnd(256,h),rnd(256,h),rnd(h)
    norm = lambda t: t * torch.rsqrt(t.square().mean(-1,keepdim=True)+1e-6)
    y = torch.empty_like(x)
    ops.rms_norm(y,x,w,1e-6)
    f = norm(x.float())
    compare("norm"+str(h),y,final=f*w,intermediate=f.to(bf)*w)
    y,skip = x.clone(),r.clone()
    ops.fused_add_rms_norm(y,skip,w,1e-6)
    z = x.float()+r.float()
    f,g = norm(z),norm(z.to(bf).float())
    scale = torch.rsqrt(z.square().mean(-1,keepdim=True)+1e-6)
    compare("add"+str(h),y,final=f*w,intermediate=f.to(bf)*w,rounded_sum=g*w,
            rounded_both=g.to(bf)*w,rounded_input=(z.to(bf)*scale).to(bf)*w,
            rounded_residual=z.to(bf)*scale*w)
    compare("skip"+str(h),skip,rounded=z)
a,b = rnd(256,9728),rnd(256,9728)
y = torch.empty_like(a)
torch.ops._C.silu_and_mul(y,torch.cat((a,b),-1))
v = torch.nn.functional.silu(a.float())
compare("silu",y,final=v*b,intermediate=v.to(bf)*b)
angles = torch.randn(256,64)
c,s = angles.cos().to(bf),angles.sin().to(bf)
q = rnd(256,128)
x,z = q.float().chunk(2,-1)
ops.rotary_embedding(torch.arange(256),q,None,128,torch.cat((c,s),-1),True)
compare("rotary",q[:,:64],final=x*c-z*s,intermediate=(x*c).to(bf)-(z*s).to(bf))
print(json.dumps(result,indent=2))
