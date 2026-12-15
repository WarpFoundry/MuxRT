"""Check the same paged BF16 attention inputs across prefill schedules."""
from argparse import ArgumentParser
import ctypes
import json
from pathlib import Path

import torch
import vllm
from vllm.vllm_flash_attn import flash_attn_varlen_func


def chunks(length, cap, peer, balanced):
    while length:
        width = cap if balanced else cap-peer
        turns = (length+width-1)//width if balanced else 1
        size = (length+turns-1)//turns if balanced else min(length, width)
        yield size
        length -= size


def test(library):
    span = ctypes.CDLL(str(library.resolve())).span
    span.argtypes = [ctypes.c_void_p]*6+[ctypes.c_uint]*2+[ctypes.c_void_p]
    torch.manual_seed(130)
    torch.set_default_device("cuda")
    stream = torch.cuda.current_stream().cuda_stream
    q = torch.randn((1024, 32, 128), dtype=torch.bfloat16)
    k, v = [torch.randn((128, 16, 8, 128), dtype=q.dtype) for _ in range(2)]
    pages = torch.randperm(128, dtype=torch.int32).view(2, 64)
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  vllm=vllm.__version__, cases=[])
    for length in (463, 607, 751, 796, 895):
        base = None
        for cap in (128, 320):
            for peer, balanced in ((0, False), (1, False), (1, True)):
                native, external = [], []
                sizes = list(chunks(length, cap, peer, balanced))
                start = 0
                for turn, size in enumerate(sizes):
                    end = start+size
                    # The peer's query lives on separate pages and advances
                    # one token in each dispatch. Only the long row is scored.
                    query = torch.cat((q[-1:], q[start:end])) if peer else q[start:end]
                    used = [48+turn, end] if peer else [end]
                    positions = ([(0, 47+turn)] if peer else [])+[(64, i) for i in range(start, end)]
                    pos = torch.tensor(positions, dtype=torch.int32)
                    output = torch.full_like(query, float("nan"))
                    args = (pos, pages, query, k, v, output)
                    status = span(*(x.data_ptr() for x in args), size+peer, peer, stream)
                    if status:
                        raise ValueError(f"CUDA status {status}")
                    offsets = [0, 1, size+1] if peer else [0, size]
                    ref = flash_attn_varlen_func(query, k, v, size, torch.tensor(offsets, dtype=torch.int32),
                                                 1024, seqused_k=torch.tensor(used, dtype=torch.int32),
                                                 block_table=pages[1-peer:], causal=True, fa_version=2)
                    native.append(output[peer:])
                    external.append(ref[peer:])
                    start = end
                x, y = torch.cat(native), torch.cat(external)
                if not torch.isfinite(x).all() or not torch.isfinite(y).all():
                    raise ValueError("invalid attention output")
                if base is None:
                    base = x, y
                result["cases"].append(dict(length=length, cap=cap, peer=peer, balanced=balanced,
                                            sizes=sizes, between=int((x != y).sum()),
                                            native=int((x != base[0]).sum()), fa2=int((y != base[1]).sum())))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(test(args.library))+"\n")
