"""Check native paged generation against a dense reference in SDK and shared scheduling."""
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from tests.harness import binaries
from tests.harness.service import ROOT, call
from tests.harness.package_checkpoints import serve
from tests.plugins.native_paged_attention import nvcc


def reference(weights, inputs):
    history = list(inputs["input_ids"])
    generated = []
    for _ in range(inputs["max_new_tokens"]):
        q = weights["query"][history[-1]]
        scores = [0.] * 8
        for token in history:
            key = weights["key"][token]
            dot = sum(x*y for x, y in zip(q, key, strict=True))
            scores[weights["value_index"][token]] += math.exp(dot/math.sqrt(32))
        # Softmax normalization is a common positive factor for all channels.
        pick = max(range(len(scores)), key=scores.__getitem__)
        generated.append(pick)
        history.append(pick)
    return dict(token_ids=generated)


def trial(root):
    compiler = nvcc()
    source = ROOT / "src/products/muxrt/examples/native_generation"
    package = root / "package"
    (package / "bin").mkdir(parents=True)
    for name in ("muxrt_model.json", "weights.json"):
        shutil.copyfile(source / name, package / name)
    # The original worker requires this exact provider. Bind it from the
    # physical queue's features before compiling the ordinary worker plan.
    manifest = package / "muxrt_model.json"
    spec = json.loads(manifest.read_text())
    slot = spec["targets"]["cuda"]["stage_composition"]["stages"]["attention"]["causal"]
    slot["variants"] = [dict(features=["cuda"], provider=slot.pop("provider"))]
    manifest.write_text(json.dumps(spec))
    subprocess.run([*compiler, "-I", ROOT / "src/platform/native/include",
                    "-I", ROOT / "src/plugins/llm/execution/native/include",
                    source / "model.cu", "-o", package / "bin/generate"], check=True)
    weights = json.loads((package / "weights.json").read_text())
    env = dict(os.environ, MUXRT_CACHE=str(root / "cache"), MUXRT_POLICY="round-robin")
    env.pop("MUXRT_CATALOG_TOOL", None)
    env.pop("MUXRT_CATALOG_ADAPTERS", None)
    deployment = dict(models=[dict(path="package", device="gpu", max_sessions=4, prewarm=False)])
    config = root / "deploy.json"
    config.write_text(json.dumps(deployment))
    catalog = json.loads(subprocess.check_output([binaries.muxrt(), "resolve", config], env=env))
    plan, = catalog["plans"]
    assert "cuda" in plan["requires"][plan["compute"][0]]
    slot = plan["stage_composition"]["stages"]["attention"]["causal"]
    assert slot["provider"] == "native-paged-f32" and "variants" not in slot
    jobs = []
    for i in range(12):
        ids = [(j*j + i*3 + j//2) % 8 for j in range(10 + i % 5)]
        jobs.append(dict(id=f"row-{i}", model="tiny-paged", task="generate", trace=True,
                         input=dict(input_ids=ids, max_new_tokens=9+i%4)))
    expected = {j["id"]: reference(weights, j["input"]) for j in jobs}
    wire = "".join(json.dumps(j) + "\n" for j in jobs)
    direct = subprocess.check_output([binaries.example("stream_input"), config, plan["id"], "--reuse"],
                                     input=wire, text=True, env=env)
    assert [json.loads(line)["ok"] for line in direct.splitlines()] == list(expected.values())
    replies = subprocess.check_output([binaries.muxrt(), "run", config], input=wire, text=True, env=env)
    turns = defaultdict(list)
    remaining = expected.copy()
    for result in map(json.loads, replies.splitlines()):
        tokens = remaining.pop(result["id"])
        assert result.get("ok") == tokens, result
        assert sum(tick["tokens"] for tick in result["trace"]) == len(tokens["token_ids"])
        cached = 0
        for tick in result["trace"]:
            turns[tick["turn"]].append(tick)
            cached += tick["work"]["count"]
            assert tick["resources"]["cached_tokens"] == cached
    assert not remaining
    widths = defaultdict(set)
    for rows in turns.values():
        assert all(r["batch_width"] == len(rows) and r["phase"] == rows[0]["phase"] for r in rows)
        assert sum(r["work"]["count"] for r in rows) <= 6
        widths[rows[0]["phase"]].add(len(rows))
    assert max(widths["prefill"]) > 1 and max(widths["decode"]) == 4, widths
    print("observed batch widths", dict(widths))
    with serve(root, deployment, env) as sock:
        job = jobs[0]
        assert call(sock, job)["ok"] == expected[job["id"]]
        def instance():
            return call(sock, {"instances": True})["instances"][plan["id"]]
        before = instance()
        report = before["load_report"]
        assert report["page_count"] == 128 and report["page_tokens"] == 4
        assert report["stage_bindings"] == {"attention": {"causal": "native-paged-f32"}}
        assert "error" in call(sock, dict(job, id="bad", input=dict(input_ids=[8], max_new_tokens=1)))
        assert call(sock, jobs[1])["ok"] == expected[jobs[1]["id"]]
        assert instance()["host_cpu"]["pid"] == before["host_cpu"]["pid"]
        assert not any(owner.get("request") for owner in call(sock, {"resources": True})["owners"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        trial(Path(tmp))
