"""Compare forced replay and automatic append on one static sliding attention mask."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from builders.graph.batch import digest, hardware, sha
from builders.graph.check_generation import Decoder, reference, run
from builders.graph.frontends import onnx_graph, torch_graph
from .graph_batch import outputs, paired


@torch.no_grad()
def compare(host, worker, optimizer, root):
    # At 513 positions, even the last two rows fall into a separate
    # verification strip. Use the same checkpoint in both source formats.
    torch.manual_seed(83)
    torch.set_num_threads(1)
    capacity, vocab, window = 513, 37, 17
    model = Decoder(capacity, vocab, 16).eval().bfloat16()
    pos = torch.arange(capacity)
    model.mask.masked_fill_(pos[:, None]-pos[None, :] >= window, -torch.inf)
    ids = pos % vocab
    pt, on = root/"window.pt2", root/"window.onnx"
    torch.export.save(torch.export.export(model, (ids,)), pt)
    torch.onnx.export(model, (ids,), on, opset_version=17, dynamo=False)
    cases = [(ids[:n].tolist(), 9) for n in (15, 34)]
    expected = [reference(model, p, n) for p, n in cases]
    previous, plans, errors = None, {}, {}
    for name, graph in (("torch", torch_graph(pt)), ("onnx", onnx_graph(on))):
        base = root/name
        graph.package(base, worker)
        for phase in ("replay", "append"):
            dest = root/f"{name}-{phase}"
            path = dest.with_suffix(".json")
            subprocess.run([sys.executable, "-I", optimizer, base, path, "--greedy"] +
                           (["--replay"] if phase == "replay" else []), check=True)
            plan = json.loads(path.read_text())
            assert (plan["fallback"] is None) == (phase == "append")
            assert plans.setdefault(phase, plan) == plan
            graph.package(dest, worker, plan=plan)
            samples, peak, _ = run(host, dest, cases, expected, phase, 7 if phase == "append" else None)
            errors[f"{name}-{phase}"] = peak
            if previous is not None:
                assert previous == samples
            previous = samples
        # A forged mask in the last strip must be rejected before publication.
        mask = next(w for w in graph.constants.values() if w["shape"] == [capacity, capacity])
        end = mask["offset"] + capacity*capacity*2
        graph.weights[end-2*capacity:end] = b"\x80\xff"*capacity
        try:
            graph.package(root/"invalid", worker, plan={**plan, **graph.identity()})
        except ValueError as exc:
            assert "empty attention row" in str(exc) and not (root/"invalid").exists(), exc
        else:
            raise AssertionError("accepted an empty final mask row")

    env = dict(os.environ, PATH="/nonexistent", MUXRT_POLICY="round-robin")
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    workloads = []
    for n in (32, 128, 256):
        prompt = ids[:n].tolist()
        request = dict(model="graph", task="forward", id="0", input=dict(token_ids=prompt, max_new_tokens=17))
        tokens, _ = reference(model, prompt, 17)
        workloads.append(((json.dumps(request)+"\n").encode(), 1, 17,
                          dict(prompt_lengths=[n], generated=17, reference_sha256=digest({"0": tokens}))))
    panels = {}
    for source, order in (("torch", ["replay", "append"]), ("onnx", ["append", "replay"])):
        commands = [[host, "run", root/f"{source}-{phase}"/"deploy.json"] for phase in order]
        trials = paired(commands, env, outputs, workloads)
        assert all(t["output_sha256"] == t["reference_sha256"] for t in trials)
        panels[source] = dict(phases=order, trials=trials)
    return dict(hardware=hardware(), host_sha256=sha(host), worker_sha256=sha(worker),
                optimizer_sha256=sha(optimizer), capacity=capacity, window=window, plans=plans,
                diagnostic_cases=cases, diagnostic_max_error=errors, diagnostic_sha256=digest(previous),
                panels=panels)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("host", "worker", "optimizer"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(compare(args.host, args.worker, args.optimizer, Path(tmp)), indent=2))
