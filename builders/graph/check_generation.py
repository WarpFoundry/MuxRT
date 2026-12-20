"""Run teacher-free token generation against full Torch prefixes and native replay."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from .frontends import onnx_graph, torch_graph
from .check_resume import check_resume


class Decoder(torch.nn.Module):
    def __init__(self, capacity, vocab, width):
        super().__init__()
        self.table = torch.nn.Embedding(vocab, width)
        self.query = torch.nn.Parameter(torch.eye(width)/width)
        self.head = torch.nn.Parameter(torch.randn(width, vocab)/width)
        self.register_buffer("mask", torch.full((capacity, capacity), -torch.inf).triu(1))

    def forward(self, ids):
        x = self.table(ids)
        scores = (x @ self.query) @ x.t()
        return (torch.softmax(scores + self.mask, dim=-1) @ x + x) @ self.head


def train(capacity, vocab):
    # A deterministic next-token task. The attention history affects the logits.
    model = Decoder(capacity, vocab, 16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.035)
    for i in range(80):
        seq = (torch.arange(capacity+1)*7+i) % vocab
        loss = torch.nn.functional.cross_entropy(model(seq[:-1]), seq[1:])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model.eval().bfloat16()


def reference(model, prompt, count):
    tokens, rows = list(prompt), []
    for pos in range(len(prompt)+count-1):
        ids = torch.tensor(tokens[:pos+1])
        result = torch.func.functional_call(model, {"mask": model.mask[:pos+1, :pos+1]}, (ids,))
        rows.append(result[-1].float())
        if pos+1 >= len(prompt):
            tokens.append(int(rows[-1].argmax()))
    return tokens[len(prompt):], torch.stack(rows)


def plain(host, folder, request):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"))
    env.pop("MUXRT_MEASURE_WORKER_STEPS", None)
    env.pop("PYTHONPATH", None)
    line = json.dumps(dict(id="plain", model="graph", task="forward", input=request))
    raw = subprocess.check_output([host, "run", folder/"deploy.json"], input=line+"\n",
                                  text=True, env=env, timeout=30)
    return json.loads(raw)


def run(host, folder, cases, expected, phase):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"), MUXRT_POLICY="round-robin",
               MUXRT_MEASURE_WORKER_STEPS="1")
    env.pop("PYTHONPATH", None)
    deploy = folder/"deploy.json"
    plan, = json.loads(subprocess.check_output([host, "resolve", deploy], env=env))["plans"]
    commands = [[host, "run", deploy], [host.parent/"examples"/"stream_input", deploy, plan["id"], "--reuse"]]
    lines = "".join(json.dumps(dict(id=str(i), model="graph", task="forward", trace=True,
                                    input=dict(token_ids=p, max_new_tokens=n, trace_logits=True)))+"\n"
                    for i, (p, n) in enumerate(cases))
    peak = 0.
    gold = []
    for cmd in commands:
        result = subprocess.run(cmd, input=lines, stdout=subprocess.PIPE, env=env,
                                text=True, check=True, timeout=60)
        rows = list(map(json.loads, result.stdout.splitlines()))
        if cmd[0] == host:
            rows.sort(key=lambda r: int(r["id"]))
        for i, (row, (ids, logits)) in enumerate(zip(rows, expected, strict=True)):
            assert row.get("ok") == {"token_ids": ids}, (str(row)[:600], ids)
            trace = row["trace"]
            assert [s["phase"] for s in trace] == [phase]*len(logits)
            samples = [s["resources"]["operators"][-1] for s in trace]
            assert [s["position"] for s in samples] == list(range(len(logits)))
            actual = torch.tensor([s["logits"] for s in samples])
            torch.testing.assert_close(actual, logits, atol=0.0078125, rtol=0.01)
            peak = max(peak, float((actual-logits).abs().max()))
            if cmd[0] == host:
                gold.append(samples)
            else:
                assert gold[i] == samples
    return gold, peak


@torch.no_grad()
def check(args, root):
    capacity, vocab = 35, 37
    with torch.enable_grad():
        model = train(capacity, vocab)
    prompt = [1, 8, 15]
    ids, _ = reference(model, prompt, 33)
    assert len(set(ids)) > 16
    cases = [(prompt, 33), ([4], 1), ([0, 7], 18), (prompt, 14), (prompt+ids[:14], 19)]
    expected = [reference(model, p, n) for p, n in cases]
    assert expected[-2][0] + expected[-1][0] == ids
    x = torch.arange(capacity)
    pt, on = root/"lm.pt2", root/"lm.onnx"
    torch.export.save(torch.export.export(model, (x,)), pt)
    torch.onnx.export(model, (x,), on, opset_version=17, dynamo=False)
    gold = None
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base = root/name
        graph.package(base, args.worker)
        result = plain(args.host, base, dict(token_ids=x.tolist()))
        full = torch.tensor(result["ok"]["values"]).reshape(capacity, vocab)
        torch.testing.assert_close(full, model(x).float(), atol=0.0078125, rtol=0.01)
        for phase in ("append", "replay"):
            dest = root/f"{name}-{phase}"
            plan = dest.with_suffix(".json")
            subprocess.run([sys.executable, "-I", args.optimizer, base, plan, "--greedy"] +
                           (["--replay"] if phase == "replay" else []), check=True)
            data = json.loads(plan.read_text())
            assert data["history"] == (["n0"] if phase == "append" else [])
            assert data.get("key_views", {}) == ({"n2": "n0"} if phase == "append" else {})
            graph.package(dest, args.worker, plan=data)
            samples, peak = run(args.host, dest, cases, expected, phase)
            if gold is None:
                for p, n, reason in [([], 1, "token count"), ([vocab], 2, "out of vocabulary"),
                                     ([-1], 1, "out of vocabulary"), ([0], 0, "generation length"),
                                     ([0, 7], capacity, "generation length")]:
                    row = plain(args.host, dest, dict(token_ids=p, max_new_tokens=n))
                    assert "ok" not in row and reason in str(row), row
                # Run without sampling instrumentation, including a page crossing.
                row = plain(args.host, dest, dict(token_ids=prompt, max_new_tokens=33))
                assert row["ok"] == dict(token_ids=ids)
                gold = samples
            assert samples == gold
            if phase == "append":
                check_resume(args.host, dest, prompt, ids, samples[0])
            print(json.dumps(dict(source=name, phase=phase, peak=peak, cases=len(cases),
                                  steps=sum(len(t) for t in samples), distinct=len(set(ids)))), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("worker", type=Path)
    parser.add_argument("--optimizer", type=Path, required=True)
    torch.manual_seed(83)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        check(parser.parse_args(), Path(tmp))
