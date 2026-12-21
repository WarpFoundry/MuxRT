"""Check offline history selection on a shared score with different consumers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch

from builders.graph.check import replay


class Fork(torch.nn.Module):
    def __init__(self, capacity, width, causal):
        super().__init__()
        for name in ("query", "key", "value"):
            self.register_buffer(name, (torch.randn(width, width)/width).bfloat16())
        pos = torch.arange(capacity)
        distance = pos[:, None] - pos[None, :]
        for name, span in (("near", 5), ("far", 21)):
            mask = torch.zeros_like(distance, dtype=torch.bfloat16)
            mask[distance >= span] = -torch.inf
            mask[distance < 0] = -torch.inf if causal or name == "near" else -0.5
            self.register_buffer(name, mask)

    def forward(self, x):
        score = (x @ self.query) @ (x @ self.key).t()
        near = torch.softmax(score + self.near, dim=-1) @ torch.relu(x)
        far = torch.softmax(score + self.far, dim=-1) @ (x @ self.value)
        return torch.relu(near + far) * x


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(host, planner, root, causal):
    torch.manual_seed(41)
    capacity, width = (1057, 128) if causal else (97, 32)
    model = Fork(capacity, width, causal).eval()
    x = torch.randn(capacity, width).bfloat16()
    inputs = [x[:n] for n in (1, 16, 17, 49, 97, capacity, 3)]
    refs = [torch.func.functional_call(model, {"near": model.near[:len(y), :len(y)],
                                               "far": model.far[:len(y), :len(y)]}, (y,)).float()
            for y in inputs]
    torch.export.save(torch.export.export(model, (x,)), root/"source.pt2")
    torch.onnx.export(model, (x,), root/"source.onnx", opset_version=17, dynamo=False)
    reports = {}
    if causal:
        rejected = root/"rejected"
        limit = subprocess.run([sys.executable, "-I", planner, root/"source.onnx", rejected,
                                "--muxrt", host, "--max-session-mib", "1"], capture_output=True)
        assert limit.returncode and b"exceeds budget" in limit.stderr and not rejected.exists()
        subprocess.run([sys.executable, "-I", planner, root/"source.onnx", root/"control",
                        "--muxrt", host], check=True, stdout=sys.stderr)
    for fmt in ("onnx", "pt2"):
        folder = root/fmt
        subprocess.run([sys.executable, "-I", planner, root/("source."+fmt), folder,
                        "--muxrt", host, "--fit-history", "--max-session-mib", "1"], check=True, stdout=sys.stderr)
        plan = json.loads((folder/"prefix-plan.json").read_bytes())
        choice = json.loads((folder/"history-choice.json").read_bytes())
        sizes = choice["workspace_bytes"]
        if causal:
            assert choice["selected"] == "bounded" and sizes["bounded"] <= 1 << 20 < sizes["full"]
            control = json.loads((root/"control/mapping.json").read_bytes())
            assert control["workspace_bytes"] == sizes["full"]
            assert sorted(plan["history_windows"].values()) == [5, 21, 21]
            assert list(plan["score_windows"].values()) == [21]
            assert len(plan["history_pages"]) == 3 and plan["fallback"] is None
        else:
            assert list(sizes) == ["full"] and choice["selected"] == "full"
            assert plan["fallback"] and not plan["history"]
        reports[fmt] = dict(choice=choice, plan_sha256=sha(folder/"prefix-plan.json"),
                            worker_sha256=sha(folder/"package/worker"))
    assert reports["onnx"] == reports["pt2"]
    # Only the runtime, probe and SDK are available under the isolated prefix.
    native = root/"runtime"
    (native/"examples").mkdir(parents=True)
    for name in ("muxrt", "muxrt-cuda-probe", "examples/stream_input"):
        shutil.copy2(host.parent/name, native/name)
    (native/"examples/muxrt-cuda-probe").symlink_to("../muxrt-cuda-probe")
    outputs = []
    phase = "append" if causal else "replay"
    with patch.dict(os.environ, {"PATH": str(native)}, clear=False):
        for fmt in reports:
            values, peak = replay(native/"muxrt", root/fmt, inputs, refs, True, phase)
            outputs.append(values)
            reports[fmt]["peak_abs_error"] = peak
        if causal:
            baseline, _ = replay(native/"muxrt", root/"control", inputs, refs, True, phase)
            assert outputs[0] == baseline
    assert outputs[0] == outputs[1]
    return dict(phase=phase, capacity=capacity, width=width, budget_mib=1, lengths=[len(y) for y in inputs], imports=reports,
                outputs_sha256=hashlib.sha256(json.dumps(outputs[0], sort_keys=True).encode()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("host", type=Path)
    parser.add_argument("planner", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("validation requires assertions")
    host, planner = args.host.resolve(), args.planner.resolve()
    files = dict(host=host, sdk=host.parent/"examples/stream_input", planner=planner,
                 worker=host.parent.parent/"libexec/muxrt-graph/worker")
    frozen = {k: sha(p) for k, p in files.items()}
    results = []
    for causal in (True, False):
        with tempfile.TemporaryDirectory() as tmp:
            results.append(check(host, planner, Path(tmp), causal))
    assert frozen == {k: sha(p) for k, p in files.items()}
    assert all(r["worker_sha256"] == frozen["worker"] for case in results for r in case["imports"].values())
    print(json.dumps(dict(sha256=frozen, results=results), indent=2))


if __name__ == "__main__":
    main()
