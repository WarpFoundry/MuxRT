"""Run a fixed cublas-prefill deployment pair with worker tracing enabled."""
import json
import os
from pathlib import Path
import subprocess
import sys


def check(host, folder):
    plan = json.loads((folder / "prefix-plan.json").read_bytes())
    expected = len(plan["linear_providers"])
    assert expected > 0
    requests = [
        dict(id=str(n), task="forward", model="graph", trace=True,
             input=dict(token_ids=list(range(1, n+1)), max_new_tokens=3))
        for n in (1, 17)
    ]
    result = subprocess.run(
        [host, "run", folder / "deploy.json"], check=True, text=True,
        env=dict(os.environ, MUXRT_MEASURE_WORKER_STEPS="bindings"),
        input="".join(json.dumps(request)+"\n" for request in requests),
        stdout=subprocess.PIPE,
    )
    answers = {}
    for line in result.stdout.splitlines():
        reply = json.loads(line)
        assert [step["phase"] for step in reply["trace"]] == ["prefill", "decode", "decode"]
        for step in reply["trace"]:
            kernels = [op.get("projection_kernel") for op in step["resources"]["operators"]]
            assert kernels.count("cublas") == (expected if step["phase"] == "prefill" else 0)
            if step["phase"] == "decode":
                assert kernels.count("tiled_projection") >= expected
        answers[reply["id"]] = reply["ok"]["token_ids"]
    assert set(answers) == {"1", "17"}
    return dict(bindings=expected, answers=answers)


if __name__ == "__main__":
    host, pair = map(Path, sys.argv[1:])
    onnx = check(host, pair / "onnx")
    pt2 = check(host, pair / "pt2")
    assert onnx == pt2
    print(json.dumps(onnx))
