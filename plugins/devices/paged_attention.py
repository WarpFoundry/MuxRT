"""Grouped-query causal attention over a device table of KV page addresses."""
import torch
import triton
import triton.language as tl


@triton.jit
def _attend(Q, PAGE_ADDR, HEAD_MAP, OUT, count, previous, head_stride, token_stride, dim_stride,
            KV_HEADS: tl.constexpr, GROUP: tl.constexpr, WIDTH: tl.constexpr, DIM: tl.constexpr, QUANTIZED: tl.constexpr, MAPPED: tl.constexpr):
    head = tl.program_id(0)
    token = tl.program_id(1)
    if MAPPED:
        kv_head = tl.load(HEAD_MAP + head)
    else:
        kv_head = head // GROUP
    dims = tl.arange(0, DIM)
    rows = tl.arange(0, WIDTH)
    q = tl.load(Q + head * head_stride + token * token_stride + dims * dim_stride)
    maximum = -float("inf")
    denom = 0.0
    numerator = tl.full((DIM,), 0., tl.float32)
    last = previous + token
    for p in range(last // WIDTH + 1):
        raw = tl.load(PAGE_ADDR + p)
        if QUANTIZED:
            address = raw.to(tl.pointer_type(tl.int8))
        else:
            address = raw.to(tl.pointer_type(Q.dtype.element_ty))
        offset = (kv_head * WIDTH + rows[:, None]) * DIM + dims[None, :]
        valid = p * WIDTH + rows <= last
        k = tl.load(address + offset, mask=valid[:, None], other=0)
        v = tl.load(address + KV_HEADS * WIDTH * DIM + offset, mask=valid[:, None], other=0)
        if QUANTIZED:
            scales = (address + 2*KV_HEADS*WIDTH*DIM).to(tl.pointer_type(tl.float32))
            row = kv_head*WIDTH + rows
            ks = tl.load(scales + row, mask=valid, other=0.)
            vs = tl.load(scales + KV_HEADS*WIDTH + row, mask=valid, other=0.)
            k = k.to(tl.float32) * ks[:,None]
            v = v.to(tl.float32) * vs[:,None]
        score = tl.sum(k.to(tl.float32) * q[None, :].to(tl.float32), 1)
        score = tl.where(valid, score.to(Q.dtype.element_ty).to(tl.float32) * (DIM ** -0.5), -float("inf"))
        top = tl.maximum(maximum, tl.max(score, 0))
        prior = tl.exp(maximum - top)
        prob = tl.exp(score - top)
        numerator = numerator * prior + tl.sum(prob[:, None] * v.to(tl.float32), 0)
        denom = denom * prior + tl.sum(prob, 0)
        maximum = top
    tl.store(OUT + (head * count + token) * DIM + dims, numerator / denom)


def attend(query, table, pool, head_map=None):
    pages = table.pages
    _, kv_heads, width, dim = pages[0].tensor.shape
    heads, count, _ = query.shape
    if dim != triton.next_power_of_2(dim) or (head_map is None and heads % kv_heads):
        raise ValueError("unsupported paged attention head layout")
    stream = torch.cuda.current_stream(query.device)
    pool.wait(pages, stream, read_only=True)
    host_addresses = torch.tensor([p.tensor.data_ptr() for p in pages], dtype=torch.int64, device="cpu", pin_memory=True)
    addresses = host_addresses.to(query.device, non_blocking=True)
    result = query.new_empty((heads, count, dim))
    try:
        _attend[(heads, count)](query, addresses, head_map, result, count, table.length-count, *query.stride(),
                                 kv_heads, heads//kv_heads, width, dim, pool.quantized, head_map is not None)
    finally:
        pool.record(pages, stream, read_only=True)
    return result
