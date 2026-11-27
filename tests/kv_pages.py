"""Check physical sharing, causal outputs, cross-stream use, and pool exhaustion on CUDA."""
import gc
import sys
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugins"))
from devices.paged_attention import attend
from runtime.kv_pages import KVPagePool, PageTable


def run():
    torch.manual_seed(17)
    width, dim, heads = 8, 64, 2
    x = torch.randn(heads, 25, dim, device="cuda", dtype=torch.bfloat16)
    value = torch.randn_like(x)
    query = torch.randn(8, 25, dim, device="cuda", dtype=x.dtype)
    size = 2 * heads * width * dim * x.element_size()
    pool = KVPagePool(width, 6 * size)
    first = pool.append(PageTable((), 0), x[:, :13], value[:, :13])
    child = pool.append(first, x[:, 13:25], value[:, 13:25])
    assert child.pages[0] is first.pages[0] and child.pages[1] is not first.pages[1]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        observed = attend(query[:, 13:], child, pool)
    torch.cuda.current_stream().wait_stream(stream)
    expected = scaled_dot_product_attention(query, x.repeat_interleave(4, 0),
                                            value.repeat_interleave(4, 0), is_causal=True)
    torch.testing.assert_close(observed, expected[:, 13:], atol=0.02, rtol=0.02)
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
    reused = pool.append(first, x[:, 13:15], value[:, 13:15])
    assert reused.length == 15 and pool.reuses > 0
    del first, reused
    torch.cuda.synchronize()
    pool.trim()
    assert pool.metrics()["allocated_bytes"] == 0


if __name__ == "__main__":
    run()
