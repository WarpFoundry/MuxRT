"""Check bounded CUDA session reservations with concurrent ragged prompt blocks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from builders.graph.batch import digest
from builders.graph.check_generation import run
from builders.graph.frontends import onnx_graph, torch_graph


class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Embedding(64, 1024)
        self.head = torch.nn.Linear(1024, 64, bias=False)
        # The odd mask would misalign the output weight in first-use order.
        self.register_buffer("mask", torch.full((513, 513), -torch.inf).triu(1))

    def forward(self, ids):
        x = self.table(ids)
        return self.head(torch.softmax(x @ x.t() + self.mask, dim=-1) @ x + x)


def reference(model, prompt):
    tokens, rows = list(prompt), []
    for i in range(17):
        n = len(tokens)
        out = torch.func.functional_call(model, {"mask": model.mask[:n, :n]}, (torch.tensor(tokens),))
        rows.append(out[-1:] if i else out)
        tokens.append(int(out[-1].argmax()))
    return tokens[len(prompt):], torch.cat(rows).float()


def measure(host, folder, jobs, expected, slots):
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin", MUXRT_MEASURE_WORKER_STEPS="1")
    env.pop("PYTHONPATH", None)
    wire = "".join(json.dumps(job)+"\n" for job in jobs)
    raw = subprocess.check_output([host, "run", folder/"deploy.json"], input=wire, text=True, env=env, timeout=120)
    answers = sorted(map(json.loads, raw.splitlines()), key=lambda r: int(r["id"]))
    assert [r["id"] for r in answers] == [j["id"] for j in jobs]
    outputs, peak, shared = [], 0., 1
    for reply, (ids, gold) in zip(answers, expected):
        assert reply.get("ok", {}).get("token_ids") == ids, str(reply.get("error"))
        ops = [op for step in reply["trace"] for op in step["resources"]["operators"]]
        shared = max(shared, max(op.get("projection_requests", 1) for op in ops))
        samples = [op for op in ops if "logits" in op]
        assert [op["position"] for op in samples] == list(range(len(gold)))
        scores = [op["logits"] for op in samples]
        actual = torch.tensor(scores)
        torch.testing.assert_close(actual, gold, atol=0.0078125, rtol=0.01)
        peak = max(peak, (actual-gold).abs().max().item())
        outputs.append((ids, scores))
        reads = [op for op in ops if op.get("rhs_pages")]
        assert reads[-1]["rhs_first_page"] >= 29
        if slots:
            assert {op["rhs_charged_bytes"] for op in reads} == {slots*16*1024*2 + 512}
    return digest(outputs), peak, shared


@torch.no_grad()
def compare(host, worker, optimizer, root):
    torch.manual_seed(83)
    torch.set_num_threads(2)
    model = Decoder().eval().bfloat16()
    model.table.weight.sign_().div_(32)
    model.head.weight.copy_(model.table.weight.roll(1, 0))
    pos = torch.arange(513)
    model.mask.masked_fill_(pos[:, None]-pos[None, :] >= 17, -torch.inf)
    ids = pos % 64
    pt, on = root/"window.pt2", root/"window.onnx"
    torch.export.save(torch.export.export(model, (ids,)), pt)
    torch.onnx.export(model, (ids,), on, opset_version=17, dynamo=False, do_constant_folding=False)
    cases = [(497, 17), (489, 16), (482, 7), (465, 13)]
    jobs = [dict(id=str(i), model="graph", task="forward", trace=True,
                 input=dict(token_ids=((pos[:n]*7+i)%64).tolist(), max_new_tokens=17,
                            trace_logits=True, prefill_rows=width)) for i, (n, width) in enumerate(cases)]
    expected = [reference(model, job["input"]["token_ids"]) for job in jobs]
    plans, budgets, outputs, errors, shared = {}, {}, set(), {}, {}
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base = root/name
        graph.package(base, worker)
        head = graph.nodes[-1]["args"][1]
        offer = json.loads((base/"mapping.json").read_bytes())["projection_layouts"]["weights"]
        assert offer[head]["layout"] == "packed"
        assert len(graph.weights) == (513*513 + 2*64*1024)*2
        for mode, slots in (("window", 0), ("ring", 6)):
            dest = root/f"{name}-{mode}"
            path = dest.with_suffix(".json")
            subprocess.run([sys.executable, "-I", optimizer, base, path, "--greedy",
                            "--prefill-rows", "17", f"--{mode}-history"], check=True)
            plan = json.loads(path.read_bytes())
            assert plans.setdefault(mode, plan) == plan
            assert plan["history_windows"] == {"n0": 17}
            assert plan.get("history_pages", {}) == ({"n0": slots} if slots else {})
            graph.package(dest, worker, plan=plan, batch_size=4)
            target = json.loads((dest/"package/muxrt_model.json").read_bytes())["targets"]["cuda"]
            state = target["execution_plan"]["states"]["n0"]
            group = target["state_spec"]["groups"][state["group"]]
            assert group["bytes_per_seq"] == (slots or 33)*16*1024*2 + 33*8
            budget = dict(workspace_bytes=json.loads((dest/"mapping.json").read_bytes())["workspace_bytes"],
                          session_mib=target["session_mib"]["$device"], history_bytes=group["bytes_per_seq"])
            assert budgets.setdefault(mode, budget) == budget
            output, errors[dest.name], shared[dest.name] = measure(host, dest, jobs, expected, slots)
            outputs.add(output)
            if slots:
                run(host, dest, [(jobs[0]["input"]["token_ids"], 17)], expected[:1], "append", 17)
        for pages in ({"n0": 5}, {"n0": 7}, {"sample": 6}):
            try:
                graph.package(root/"invalid", worker, plan=dict(plan, history_pages=pages), batch_size=4)
            except ValueError as exc:
                assert "history page" in str(exc) and not (root/"invalid").exists(), exc
            else:
                raise AssertionError("accepted incorrect history page count")
    assert len(outputs) == 1
    assert budgets["window"]["workspace_bytes"]-budgets["ring"]["workspace_bytes"] == 27*16*1024*2
    assert budgets["window"]["session_mib"] > budgets["ring"]["session_mib"]
    return dict(cases=cases, generation=17, budgets=budgets, peak_error=errors,
                max_projection_requests=shared, output_digest=outputs.pop(), plans=plans)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "worker", "optimizer"):
        parser.add_argument(key, type=Path)
    with TemporaryDirectory() as temp:
        print(json.dumps(compare(**vars(parser.parse_args()), root=Path(temp)), indent=2))
