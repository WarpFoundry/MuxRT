"""Compare bounded layouts with native execution and verify measured selection."""
from pathlib import Path
import json
import runpy
import subprocess
import sys

from builders.graph.ir import prefill_weight_bytes

here = Path(__file__).resolve().parent
previous = here.parent/"replay-events"
checks = runpy.run_path(str(previous/"recheck.py"))
read = checks["read"]
config = json.loads((here/"strategy.json").read_bytes())["trials"]


def check_layout(graph, plan):
    weights = plan["linear_providers"]
    private = dict(decode_layout="packed", prefill="cublas", decode="native")
    shared = dict(private, prefill_storage="shared", min_rows=config["shared_prefill_min_rows"])
    assert all(b in (private, shared) for b in weights.values())
    size = prefill_weight_bytes(dict(graph, prefix=plan))
    assert size <= config["prefill_weight_mib"] * 2**20
    return size / 2**20


def fixed(root):
    name = root.name
    prior = json.loads((here.parent/"composed-suite"/name/"build.json").read_bytes())
    control = json.loads((previous/name/"policy.json").read_bytes())
    checks["check_fixed"](root, prior, control)
    graph = read(here.parent/"decode-traffic"/f"{name}-manifest.json.gz")["targets"]["cuda"]["worker_options"]["graph"]
    before = read(previous/name/"body.json.gz")
    after = read(root/"body.json.gz")
    assert set(before["linear_providers"]) == set(after["linear_providers"])
    assert dict(after, linear_providers=before["linear_providers"]) == before
    print(name, "additional MiB", prefill_weight_bytes(dict(graph, prefix=before)) / 2**20,
          "to", check_layout(graph, after))
    return graph, control


def verify(root, optimizer):
    graph, control = fixed(root)
    trials = read(root/"trials.json.gz")
    plans = trials["plans"]
    bounded = {k for k in plans if "bounded_prefill" in k}
    assert "combined_graph_reserved_bounded_prefill" in bounded
    for name in bounded:
        check_layout(graph, plans[name])
    policy = json.loads((root/"policy.json").read_bytes())
    paths = [root/f"run-{i}.json.gz" for i in range(2)]
    protected = control["artifact"]["graph_sha256"]
    for path in paths:
        report = read(path)
        assert report["artifacts"]["combined_graph"] == control["artifact"]
        assert set(report["artifacts"]) == set(plans)
        assert report["host_sha256"] == control["host_sha256"]
    replay = subprocess.check_output([
        optimizer, "select-graph-v1", paths[0], "--repeat", paths[1],
        "--require-top-scores", "--decode-first", "--min-speedup", "1",
        "--max-session-mib", "128", "--protect-graph", protected,
        "--verify-policy", root/"policy.json"])
    assert json.loads(replay) == policy
    print(root.name, len(plans), "plans, selected", policy["selected"])


if __name__ == "__main__":
    for checkpoint in ("smol", "qwen"):
        verify(here/checkpoint, sys.argv[1])
