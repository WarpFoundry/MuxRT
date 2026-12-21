"""Compare two fixed-width plans across both graph formats."""
import json
import os
from pathlib import Path
import sys

from builders.graph.batch import inspect, sha
from builders.graph.widths import jobs, outputs, paired, diagnostic, binding_widths, current_scheduler, CudaDevice


def compare(host, root):
    commands, labels, plans = [], [], {}
    baseline = None
    env = dict(os.environ, MUXRT_POLICY=current_scheduler())
    for name in ("plain", "dual"):
        plan = json.loads((root/name/"onnx/prefix-plan.json").read_bytes())
        changes = {key: len(plan.pop(key, {})) for key in ("parallel_linear", "residual_rms")}
        assert all(changes.values()) if name == "dual" else not any(changes.values())
        plans[name] = dict(changes=changes)
        for fmt in ("onnx", "pt2"):
            folder = root/name/fmt
            width, info = inspect(folder, fixed_sessions=4)
            assert width == 4
            if fmt == "onnx":
                plans[name]["graph"] = info["graph_sha256"]
            assert info["graph_sha256"] == plans[name]["graph"]
            commands.append([host, "run", folder/"deploy.json"])
            labels.append(name+"/"+fmt)
            digest, _, widths = diagnostic(commands[-1], env)
            identity = (plan, info["weights_sha256"], info["worker_sha256"], digest)
            if baseline is None:
                baseline = identity
            assert baseline == identity
            if name == "dual":
                for phase in ("prefill", "decode"):
                    for kind in changes:
                        assert widths[phase+"."+kind] > 1
    workloads = [(jobs(lengths, n), len(lengths), n, dict(prompt_lengths=lengths, generated=n))
                 for lengths, n in [([3, 4, 1, 7, 11, 4, 5, 6], 16), ([8, 9, 16, 17, 2, 5, 6, 1], 8)]]
    trials = paired(commands, env, outputs, workloads)
    for name, cmd in zip(plans, commands[::2], strict=True):
        observed = [binding_widths(cmd, env, t) for t in trials]
        plans[name]["widths"] = {k: min(row[k] for row in observed) for k in observed[0]}
    return dict(labels=labels, plans=plans, trials=trials, weights_sha256=info["weights_sha256"],
                worker_sha256=info["worker_sha256"], host_sha256=sha(host),
                hardware=CudaDevice(host).hardware, diagnostic_sha256=digest,
                scheduler=env["MUXRT_POLICY"])


if __name__ == "__main__":
    print(json.dumps(compare(*map(Path, sys.argv[1:])), indent=2))
