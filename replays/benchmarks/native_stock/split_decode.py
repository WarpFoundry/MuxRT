"""Check one-token-per-sequence CUDA attention against vLLM FA2 with a 1024-slot graph."""
import argparse
import ctypes
import json
from pathlib import Path

import torch
import vllm
from vllm.vllm_flash_attn import flash_attn_varlen_func


def verify(library, batch, reference_batch=None):
    decode = ctypes.CDLL(str(library.resolve())).decode
    decode.argtypes = [ctypes.c_void_p]*10+[ctypes.c_uint]
    stream = torch.cuda.current_stream().cuda_stream
    torch.manual_seed(130)
    torch.set_default_device("cuda")
    parts = torch.full((batch, 8, 32, 132), float("nan"))
    out = torch.empty((batch, 32, 128))
    reference_batch = reference_batch or batch
    cumulative = torch.arange(reference_batch+1, dtype=torch.int32)
    errors = torch.zeros(1024, dtype=torch.int64)
    cache_errors = torch.zeros_like(errors)
    for n in range(1, 1025):
        q = torch.randn((batch, 32, 128), dtype=torch.bfloat16)
        k, v = [torch.randn((64*batch, 16, 8, 128), dtype=torch.bfloat16) for _ in range(2)]
        ids = torch.randperm(batch*64, dtype=torch.int32).view(batch, 64)
        used = torch.tensor([n, 1025-n][:batch], dtype=torch.int32)
        def attention(query, lengths, pages):
            return flash_attn_varlen_func(query, k, v, 1, cumulative, 1024, seqused_k=lengths,
                                          block_table=pages, causal=True, fa_version=2, num_splits=0)

        if reference_batch == batch:
            ref = attention(q, used, ids)
        elif reference_batch == 1:
            ref = torch.cat([attention(q[i:i+1], used[i:i+1], ids[i:i+1]) for i in range(batch)])
        else:
            # FA2 selects partitions from the batch size. A read-only
            # duplicate supplies a second query without changing its KV.
            ref = attention(q.repeat(2, 1, 1), used.repeat(2), ids.repeat(2, 1))[:1]
        tables = torch.arange(batch, dtype=torch.int32)*64
        pos = torch.stack((tables, used-1), dim=1)
        page = ids[torch.arange(batch), (used-1)//16]
        row = (used-1)%16
        key, value = k[page, row].float(), v[page, row].float()
        # Preserve the complete shuffled pools, including unused pages.
        expected_k, expected_v = k.clone(), v.clone()
        k[page, row] = v[page, row] = float("nan")
        args = (pos, ids, q.float(), key, value, k, v, parts, out)
        status = decode(*(x.data_ptr() for x in args), stream, batch)
        if status:
            raise ValueError(f"CUDA error {status} at length {n}")
        cache_errors[n-1] = ((k.view(torch.int16) != expected_k.view(torch.int16)).sum()
                            + (v.view(torch.int16) != expected_v.view(torch.int16)).sum())
        errors[n-1] = (out.bfloat16() != ref).sum()
    return dict(reference_batch=reference_batch, gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), vllm=vllm.__version__,
                lengths=len(errors), elements=out.numel()*len(errors), mismatches=int(errors.sum()),
                cache_mismatches=int(cache_errors.sum()),
                failed_cache_lengths=(cache_errors.nonzero().flatten()+1).tolist(),
                failed_lengths=(errors.nonzero().flatten()+1).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--batch", type=int, choices=(1,2), default=1)
    parser.add_argument("--reference-batch", type=int, choices=(1, 2),
                        help="FA2 batch width for the same queries and paged cache")
    args = parser.parse_args()
    result = verify(args.library, args.batch, args.reference_batch)
    print(json.dumps(result))
    if result["mismatches"] or result["cache_mismatches"]:
        raise SystemExit(1)
