"""Compare prefix execution with full recomputation for each source and length."""
import argparse
import json
from pathlib import Path
import tempfile

import torch

from .check import replay
from .frontends import torch_graph, onnx_graph
from .prefix import analyze


class Block(torch.nn.Module):
    def __init__(self, masking, length, width):
        super().__init__()
        if masking != "none":
            bias = -torch.inf if masking == "strict" else -1.
            self.register_buffer("mask", torch.triu(torch.full((length, length), bias, dtype=torch.bfloat16), 1))
        self.register_buffer("projection", torch.randn(width, width).bfloat16()/8)

    def forward(self, x):
        q = x @ self.projection
        scores = q @ x.t()
        if hasattr(self, "mask"):
            scores = scores + self.mask
        return torch.softmax(scores, dim=-1) @ x + torch.relu(q)


def reference(module, x):
    # Re-evaluate the original model at the requested length. Crop only its
    # constant attention bias. No interpreter or planner is shared with CUDA.
    def crop(name, value):
        return value[:len(x), :len(x)] if name.endswith(".mask") else value
    weights = {key: crop(key, value) for key, value in module.named_buffers()}
    return torch.func.functional_call(module, weights, (x,)).float()


def check_work(trace, graph, proof, append):
    for pos, step in enumerate(trace):
        records = step["resources"]["operators"]
        for i, (record, axis, node) in enumerate(zip(records, proof.axes, graph.nodes, strict=True)):
            count = 1 if append else pos+1
            m, n = node["shape"]
            extent = {"keys": (m, count), "rows": (count, n)}.get(axis, (count, pos+1))
            assert record["node"] == i and (record["rows"], record["columns"]) == extent
            history = append and f"n{i}" in proof.history
            assert record["storage_bytes"] == (1 if append and not history else m)*n*2
            copied = 2*pos*(m if axis == "keys" else n) if history else 0
            assert record["history_bytes"] == copied


def check_case(host, worker, root, masking, length, width):
    module = torch.nn.Sequential(Block(masking, length, width), Block(masking, length, width))
    x = torch.randn(length, width).bfloat16()
    pt, on = root/"source.pt2", root/"source.onnx"
    torch.export.save(torch.export.export(module, (x,)), pt)
    torch.onnx.export(module, (x,), on, opset_version=17, dynamo=False)
    graphs = {"torch": torch_graph(pt), "onnx": onnx_graph(on)}
    inputs = [x[:i] for i in range(1, length+1)] + [torch.randn_like(x)[:3]]
    expected = [reference(module, values) for values in inputs]
    stable = masking == "strict"
    assert torch.equal(expected[0], expected[length-1][:1]) == stable
    gold, peak, work = None, 0., {}
    for source, graph in graphs.items():
        proof = analyze(graph)
        assert bool(proof.history) == stable
        assert (proof.fallback is None) == stable
        for mode in ("prefix", "replay"):
            folder = root/f"{source}-{mode}"
            graph.package(folder, worker, mode=mode)
            phase = "append" if mode == "prefix" and stable else "replay"
            def observe(trace):
                check_work(trace, graph, proof, phase == "append")
                if len(trace) == length:
                    # Compare one attention layer and all history copies, per request.
                    score = proof.axes.index("scores")
                    samples = [s["resources"]["operators"] for s in trace]
                    summary = dict(rows=sum(t[score]["rows"] for t in samples),
                                   cells=sum(t[score]["rows"]*t[score]["columns"] for t in samples),
                                   score_bytes=samples[0][score]["storage_bytes"],
                                   copied=sum(op["history_bytes"] for t in samples for op in t))
                    assert work.setdefault(phase, summary) == summary

            out, error = replay(host, folder, inputs, expected, True, phase, observe)
            if gold is None:
                gold = out
            assert out == gold, (source, mode)
            peak = max(error, peak)
        if stable:
            # Keep the plan and its metadata identical. Change one future
            # position in a packed causal mask from -inf to finite zero.
            folder = root/f"{source}-prefix"
            weights = folder/"package"/"weights.bin"
            data = bytearray(weights.read_bytes())
            bias = next(n for n, kind in zip(graph.nodes, proof.axes, strict=True) if kind == "bias")
            mask = next(arg for arg in bias["args"] if arg in graph.constants)
            offset = graph.constants[mask]["offset"] + 2
            assert data[offset:offset+2] == b"\x80\xff"
            data[offset:offset+2] = bytes(2)
            weights.write_bytes(data)
            try:
                replay(host, folder, inputs[:1], expected[:1], False)
            except AssertionError as exc:
                assert "unproven causal mask" in str(exc), exc
            else:
                raise AssertionError("accepted false causal proof")
    print(json.dumps(dict(mask=masking, capacity=length, width=width, error=peak,
                          states=sorted(proof.history), fallback=proof.fallback, work=work)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    args = parser.parse_args()
    torch.manual_seed(83)
    torch.set_num_threads(1)
    for mask, length, width in [("strict", 6, 8), ("finite", 6, 6), ("none", 6, 8),
                                 ("strict", 35, 8)]:
        with tempfile.TemporaryDirectory() as work:
            check_case(args.host, args.worker, Path(work), mask, length, width)


if __name__ == "__main__":
    main()
