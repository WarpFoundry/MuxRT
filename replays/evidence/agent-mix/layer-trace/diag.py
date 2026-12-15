import json,numpy as np,sys
from pathlib import Path
root=Path(sys.argv[1])
def read(folder,key):
    return np.fromfile(root/folder/key,np.float32).reshape(192,-1)
def bf(x):
    t=x.view(np.uint32)
    return ((t+32767+((t>>16)&1))&np.uint32(0xffff0000)).view(np.float32)
result=[]
for i in range(36):
    line={}
    for name in "qkva":
        key=f"{i}-{name}"
        ref=read("reference",key)
        out=bf(read(sys.argv[2],key))
        line[name]=[int((ref!=out).sum()),int((ref!=out).any(axis=1).sum()),float(np.max(abs(ref-out)))]
    result.append(line)
print(json.dumps(result))
