"""Measure explicit BF16 attention with two masks reading the same scores."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from builders.graph.batch import digest, sha
from builders.graph.device import hardware
from builders.graph.check_generation import run
from builders.graph.frontends import onnx_graph, torch_graph
from .graph_batch import outputs, paired


class Branches(torch.nn.Module):
    def __init__(self, capacity):
        super().__init__()
        self.table = torch.nn.Embedding(64, 32)
        self.head = torch.nn.Linear(32, 64, bias=False)
        pos = torch.arange(capacity)
        age = pos[:, None]-pos[None, :]
        self.register_buffer("near", torch.zeros_like(age, dtype=torch.float).masked_fill(
            (age < 0) | (age >= 17), -torch.inf))
        self.register_buffer("far", torch.full_like(age, 0.125, dtype=torch.float).masked_fill(
            (age < 0) | (age >= 41) | (age % 3 == 2), -torch.inf))

    def forward(self, ids):
        x = self.table(ids)
        scores = x @ x.t()
        near = torch.softmax(scores + self.near, dim=-1) @ x
        far = torch.softmax(self.far + scores, dim=-1) @ x
        return self.head(x + near + far)


@torch.no_grad()
def compare(host, worker, optimizer, root):
    torch.manual_seed(98)
    torch.set_num_threads(2)
    capacity = 1025
    model = Branches(capacity).eval().bfloat16()
    model.table.weight.sign_().div_(8)
    model.head.weight.copy_(model.table.weight.roll(1, 0))
    ids = torch.arange(capacity)*7 % 64
    pt, on = root/"scores.pt2", root/"scores.onnx"
    torch.export.save(torch.export.export(model, (ids,)), pt)
    torch.onnx.export(model, (ids,), on, opset_version=17, dynamo=False, do_constant_folding=False)
    cases, expected, workloads = [], [], []
    for length in (32, 511, 1009):
        prompt = ids[:length].tolist()
        tokens, rows = list(prompt), []
        for i in range(17):
            n = len(tokens)
            masks = {name: mask[:n, :n] for name, mask in model.named_buffers()}
            logits = torch.func.functional_call(model, masks, (torch.tensor(tokens),))
            rows.append(logits[-1:] if i else logits)
            tokens.append(int(logits[-1].argmax()))
        cases.append((prompt, 17))
        expected.append((tokens[length:], torch.cat(rows).float()))
        job = dict(model="graph", task="forward", id="0", input=dict(token_ids=prompt, max_new_tokens=17))
        workloads.append(((json.dumps(job)+"\n").encode(), 1, 17,
                          dict(prompt=length, reference_sha256=digest({"0": tokens[length:]}))))
    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    plans, budgets, panels, errors, previous = {}, {}, {}, {}, None
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base = root/name
        graph.package(base, worker)
        order = ["ring", "compact"]
        if name == "onnx":
            order.reverse()
        commands = []
        for mode in order:
            dest = root/f"{name}-{mode}"
            path = dest.with_suffix(".json")
            compact = mode == "compact"
            subprocess.run([sys.executable, "-I", optimizer, base, path, "--greedy", "--ring-history"]
                           + (["--compact-scores"] if compact else []), check=True)
            plan = json.loads(path.read_bytes())
            assert plans.setdefault(mode, plan) == plan
            assert plan["history_windows"] == {"n0": 41}
            assert plan.get("score_windows", {}) == ({"n2": 41} if compact else {})
            graph.package(dest, worker, plan=plan)
            mapping = json.loads((dest/"mapping.json").read_bytes())
            budget = {k: mapping[k] for k in ("scratch_bounds", "workspace_bytes", "scratch_slots")}
            assert budgets.setdefault(mode, budget) == budget
            samples, errors[dest.name], _ = run(host, dest, cases, expected, "append", 128)
            if previous is not None:
                assert previous == samples
            previous = samples
            commands.append([host, "run", dest/"deploy.json"])
            if compact:
                try:
                    graph.package(root/"unsafe", worker, plan=dict(plan, score_windows={"n2": 17}))
                except ValueError as exc:
                    assert "score window hides" in str(exc) and not (root/"unsafe").exists(), exc
                else:
                    raise AssertionError("ignored a second score reader")
        trials = paired(commands, env, outputs, workloads * 3)
        assert all(t["output_sha256"] == t["reference_sha256"] for t in trials)
        panels[name] = dict(order=order, trials=trials)
    assert budgets["compact"]["workspace_bytes"] < budgets["ring"]["workspace_bytes"]
    return dict(hardware=hardware(host), host_sha256=sha(host), worker_sha256=sha(worker),
                optimizer_sha256=sha(optimizer), capacity=capacity, generated=17, plans=plans,
                budgets=budgets, diagnostic_max_error=errors, diagnostic_sha256=digest(previous), panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "worker", "optimizer"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--keep-packages", type=Path, help="create a new directory for follow-up SDK comparisons")
    args = vars(parser.parse_args())
    root = args.pop("keep_packages")
    if root is None:
        with TemporaryDirectory() as temp:
            report = compare(**args, root=Path(temp))
    else:
        root.mkdir()
        report = compare(**args, root=root)
    print(json.dumps(report, indent=2))
