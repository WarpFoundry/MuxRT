"""Paired end-to-end timing for prompt blocks on a single loaded CUDA graph."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import statistics
import subprocess
import sys
import tempfile
import time

import torch

from builders.graph.check_generation import train, reference
from builders.graph.frontends import torch_graph, onnx_graph


def measure(host, folder, tokens, expected):
    env = dict(os.environ, MUXRT_CACHE=str(folder/"cache"))
    for key in ("PYTHONPATH", "MUXRT_MEASURE_WORKER_STEPS", "EDGE_MEASURE_WORKER_STEPS"):
        env.pop(key, None)
    deploy = folder/"deploy.json"
    plan, = json.loads(subprocess.check_output([host, "resolve", deploy], env=env))["plans"]
    command = [host.parent/"examples"/"stream_input", deploy, plan["id"], "--reuse"]
    samples = []
    with subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        def exchange(message):
            wire = (json.dumps(message)+"\n").encode()
            start = time.perf_counter_ns()
            proc.stdin.write(wire)
            proc.stdin.flush()
            if not select.select([proc.stdout], [], [], 30)[0]:
                proc.kill()
                raise TimeoutError("SDK response")
            line = proc.stdout.readline()
            elapsed = (time.perf_counter_ns()-start)/1e6
            return json.loads(line), elapsed

        try:
            for pair in range(-4, 24):
                for width in ((1, 16) if pair % 2 == 0 else (16, 1)):
                    row, first = exchange(dict(id="paired", task="forward", model="graph",
                        input=dict(token_ids=tokens, max_new_tokens=1, more_generation=True,
                                   prefill_rows=width)))
                    assert row["partial"]["token_ids"] == expected[:1], row
                    row, rest = exchange(dict(sequence=0, end=True, data=dict(max_new_tokens=16)))
                    assert row["ok"]["token_ids"] == expected, row
                    if pair >= 0:
                        samples.append(dict(pair=pair, rows=width, first_ms=first, next16_ms=rest))
        finally:
            proc.stdin.close()
        assert proc.wait(timeout=15) == 0
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("host", "worker", "optimizer"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    torch.manual_seed(83)
    torch.set_num_threads(1)
    model = train(144, 37)
    prompt = [(1+7*i) % 37 for i in range(128)]
    with torch.no_grad():
        expected, _ = reference(model, prompt, 17)
    samples, medians = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        x = torch.arange(144) % 37
        torch.export.save(torch.export.export(model, (x,)), root/"lm.pt2")
        torch.onnx.export(model, (x,), root/"lm.onnx", opset_version=17, dynamo=False)
        graphs = {"torch": torch_graph(root/"lm.pt2"), "onnx": onnx_graph(root/"lm.onnx")}
        assert graphs["torch"].identity() == graphs["onnx"].identity()
        for name, graph in graphs.items():
            base, plan, folder = root/name, root/f"{name}.json", root/f"{name}-run"
            graph.package(base, args.worker)
            subprocess.run([sys.executable, "-I", args.optimizer, base, plan, "--greedy"], check=True)
            graph.package(folder, args.worker, plan=json.loads(plan.read_text()))
            samples[name] = measure(args.host, folder, prompt, expected)
            medians[name] = {rows: {k: statistics.median(s[k] for s in samples[name] if s["rows"] == rows)
                                    for k in ("first_ms", "next16_ms")} for rows in (1, 16)}
        print(json.dumps(dict(hardware=torch.cuda.get_device_name(), prompt_tokens=128,
                              generated=expected, **graphs["torch"].identity(),
                              worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest(),
                              medians_ms=medians, samples=samples), indent=2))


if __name__ == "__main__":
    main()
