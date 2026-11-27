"""Check physical sharing, causal outputs, cross-stream use, and pool exhaustion on CUDA."""
import gc
import sys
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from devices.paged_attention import attend
from runtime.kv_pages import KVPagePool, PageTable


def run(kv_format):
    torch.manual_seed(17)
    width, dim, heads = 8, 64, 2
    x = torch.randn(heads, 25, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(x)
    query = torch.randn(8, 25, dim, device="cuda", dtype=x.dtype)
    quantized = kv_format == "int8-token-head"
    if quantized:
        x[0,2] = 0
        value[-1,4,0] = 31
    size = 2 * heads * width * (dim + 4 if quantized else dim * x.element_size())
    pool = KVPagePool(width, 6 * size,kv_format)
    first = pool.append(PageTable((), 0), x[:, :13], value[:, :13])
    # Four groups remain. The five valid positions of the shared tail are copied.
    assert pool.append_capacity(first.length, size) == 4 * width - 5
    assert pool.append_capacity(first.length, 2 * size) == 2 * width - 5
    child = pool.append(first, x[:, 13:25], value[:, 13:25])
    assert child.pages[0] is first.pages[0] and child.pages[1] is not first.pages[1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        observed = attend(query[:, 13:], child, pool)
    torch.cuda.current_stream().wait_stream(stream)
    if quantized:
        from runtime.placement import Transfers
        archive = pool.export(child,Transfers())
        for plane,t in enumerate([x,value]):
            # Derive the reference per-position using the whole contiguous source.
            scale = t.float().abs().amax(-1)/127
            scale[scale == 0] = 1
            packed = (t.float()/scale.unsqueeze(-1)).round().clamp(-127,127).to(torch.int8)
            assert torch.equal(archive[plane],packed.cpu())
            assert torch.equal(archive[plane+2],scale.cpu())
        x = (archive[0].float()*archive[2].unsqueeze(-1)).to(device="cuda",dtype=query.dtype)
        value = (archive[1].float()*archive[3].unsqueeze(-1)).to(device="cuda",dtype=query.dtype)
        assert all(p.buffer.scales.untyped_storage().data_ptr() == p.tensor.data_ptr()
                   for p in child.pages)
    expected = scaled_dot_product_attention(query, x.repeat_interleave(4, 0),
                                            value.repeat_interleave(4, 0), is_causal=True)
    torch.testing.assert_close(observed, expected[:, 13:], atol=0.02, rtol=0.02)
    for mapping in ([1, 0, 1, 1, 0, 1, 0], [1]):
        indices = torch.tensor(mapping, device=query.device)
        subset = query[:len(mapping)]
        mapped = attend(subset[:, 13:], child, pool, indices)
        direct = scaled_dot_product_attention(subset, x.index_select(0, indices),
                                              value.index_select(0, indices), is_causal=True)
        torch.testing.assert_close(mapped, direct[:, 13:], atol=0.02, rtol=0.02)
    parent_output = attend(query[:, :13], first, pool)
    torch.testing.assert_close(parent_output, expected[:, :13], atol=0.02, rtol=0.02)
    try:
        pool.append(child, x, value)
    except MemoryError:
        pass
    else:
        raise AssertionError("expected physical page capacity to reject the append")
    assert torch.equal(parent_output, attend(query[:, :13], first, pool))
    del child
    gc.collect()
    assert pool.append_capacity(first.length, size) == 4 * width - 5
    reused = pool.append(first, x[:, 13:15], value[:, 13:15])
    assert reused.length == 15 and pool.reuses > 0
    del first, reused
    torch.cuda.synchronize()
    pool.trim()
    assert pool.metrics()["allocated_bytes"] == 0


def restore_retired_inference_page(layout):
    from runtime.placement import Transfers
    x = torch.arange(16, device="cuda", dtype=torch.float32).reshape(1, 4, 4)
    pool = KVPagePool(8, 512, layout)
    with torch.inference_mode():
        table = pool.append(PageTable((), 0), x, x + 1)
    transfers = Transfers()
    snapshot = pool.export(table, transfers)
    address = table.pages[0].tensor.data_ptr()
    del table
    restored = pool.restore(*snapshot[:2], "cuda", transfers, snapshot[2:])
    assert restored.pages[0].tensor.data_ptr() == address and pool.reuses == 1
    for actual, expected in zip(pool.export(restored, transfers), snapshot, strict=True):
        assert torch.equal(actual, expected)


if __name__ == "__main__":
    for layout in ["native","int8-token-head"]:
        run(layout)
        restore_retired_inference_page(layout)
