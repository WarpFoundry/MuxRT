"""Verify that mixed SafeTensors only replace the declared projection tensors."""
from hashlib import sha256
import json
from pathlib import Path
import sys


def tensors(root, select):
    index = json.loads((root/"model.safetensors.index.json").read_bytes())["weight_map"]
    result = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("invalid shard")
        with (root/shard).open("rb") as stream:
            size = int.from_bytes(stream.read(8),"little")
            if not 0 < size <= 16*1024*1024:
                raise ValueError("invalid header size")
            header = json.loads(stream.read(size))
            for name, info in header.items():
                if name == "__metadata__" or not select(name):
                    continue
                if index[name] != shard or name in result:
                    raise ValueError("invalid index")
                start, end = info["data_offsets"]
                stream.seek(8 + size + start)
                digest = sha256()
                if not 0 <= start < end:
                    raise ValueError("invalid tensor span")
                for offset in range(start,end,2**20):
                    n = min(2**20,end-offset)
                    data = stream.read(n)
                    if len(data) != n:
                        raise ValueError("truncated tensor")
                    digest.update(data)
                result[name] = (info["dtype"],info["shape"],end-start,digest.hexdigest())
    if set(result) != {k for k in index if select(k)}:
        raise ValueError("incomplete tensor index")
    return result


def check(bf16, fitted, mixed):
    config = json.loads((mixed/"config.json").read_bytes())
    modules = config["quantization_config"]["ignore"]
    names = {k+".weight" for k in modules if k != "lm_head"}
    config["quantization_config"]["ignore"] = ["lm_head"]
    if config != json.loads((fitted/"config.json").read_bytes()):
        raise ValueError("unrelated configuration change")
    original = tensors(bf16, names.__contains__)
    packed = tensors(fitted, lambda _: True)
    current = tensors(mixed, lambda _: True)
    if original.keys() != names or any(v[0] != "BF16" for v in original.values()):
        raise ValueError("invalid ignored projection")
    old_size = sum(v[2] for v in packed.values())
    for name in names:
        for suffix in ("_packed","_scale","_shape"):
            del packed[name+suffix]
    if current != {**packed, **original}:
        raise ValueError("unexpected changed tensor")
    return dict(restored=len(original), unchanged=len(packed),
                extra_tensor_bytes=sum(v[2] for v in current.values())-old_size)


if __name__ == "__main__":
    print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
